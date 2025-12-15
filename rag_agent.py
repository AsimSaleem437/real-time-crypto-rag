# rag_agent.py — production-ready (Z.AI only, no OpenAI, no dummy data)
import os
import time
from typing import List
from datetime import datetime, timezone
from dotenv import load_dotenv
from rich import print
import requests
import json
from pathlib import Path

from embeddings_store import VectorStore
from fetch_news import fetch_recent_articles

load_dotenv()

# File where ingest_live.py persists the latest snapshot
LATEST_FILE = Path("latest_snapshot.json")

def load_latest_from_file():
    """
    Read latest_snapshot.json and return a list of snapshot dicts.
    - If file contains a JSON array, return it directly.
    - If file contains a single object, return [obj].
    - If file missing or parse fails, return [].
    """
    if LATEST_FILE.exists():
        try:
            data = json.loads(LATEST_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data  # already a list of snapshots
            if isinstance(data, dict):
                return [data]
            # unexpected shape
            return []
        except Exception as e:
            print("[load_latest_from_file] parse error:", e)
            return []
    return []

# Keys / config
ZAI_API_KEY = os.getenv("ZAI_API_KEY")
ZAI_ENDPOINT = "https://api.z.ai/api/paas/v4/chat/completions"
ZAI_MODEL = "glm-4.5-flash"  # change as needed

# ---------------------------
# Prompt builder / formatting
# ---------------------------
def fmt_ts(ts):
    """Format unix timestamp to ISO UTC if numeric, otherwise return as-is."""
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except Exception:
        try:
            # sometimes ts is ISO string already
            return str(ts)
        except Exception:
            return "N/A"

def build_prompt(latest_snapshots: List[dict], retrieved_docs: List[dict]) -> str:
    s = [
        "You are a market analyst bot. Provide a one line recommendation (BUY/SELL/HOLD), 3 bullet reasons, and confidence (low/medium/high)."
    ]
    s.append("\n--- Price summary (most recent) ---")
    if not latest_snapshots:
        s.append("No price snapshots available.")
    for snap in (latest_snapshots or [])[-6:]:
        src = snap.get("source", "unknown")
        ts = snap.get("timestamp", "")
        data = snap.get("data") or {}
        if src == "coingecko" and isinstance(data, dict):
            btc = data.get("bitcoin", {}) or {}
            price = btc.get("usd") or btc.get("USD") or "N/A"
            change24 = btc.get("usd_24h_change") or btc.get("USD_24H_CHANGE") or "N/A"
            s.append(f"{src} time={fmt_ts(ts)} price=${price} 24h_change={change24}")
        elif src == "binance_trade":
            p = data.get("p") or data.get("price") or "N/A"
            s.append(f"{src} time={fmt_ts(ts)} last_trade_price={p}")
        else:
            # generic fallback snippet
            snippet = str(data)[:120].replace("\n", " ")
            s.append(f"{src} time={fmt_ts(ts)} data_snippet={snippet}")
    s.append("\n--- Top news & signals (cleaned) ---")
    if not retrieved_docs:
        s.append("No retrieved news/docs available.")
    for d in (retrieved_docs or [])[:5]:
        # prefer explicit title, else extract from the 'text' field (we store "Title - Summary")
        title = d.get("title") or ""
        if not title:
            txt = d.get("text", "")
            if " - " in txt:
                title = txt.split(" - ", 1)[0].strip()
            else:
                title = txt[:80].strip()
        summary = (d.get("summary") or d.get("text") or "")[:300]
        s.append(f"- {title}: {summary} (source:{d.get('source')})")
    s.append("\nAnswer concisely.")
    return "\n".join(s)

# ---------------------------
# Z.AI call (robust)
# ---------------------------
def call_llm_zai(prompt: str, system_prompt: str = "You are a market analyst bot.", timeout: int = 60) -> str:
    """
    Call Z.AI chat completions endpoint. Raises Exception on final failure.
    """
    if not ZAI_API_KEY:
        raise RuntimeError("ZAI_API_KEY not set in environment (.env) - please add ZAI_API_KEY=...")

    headers = {
        "Content-Type": "application/json",
        "Accept-Language": "en-US,en",
        "Authorization": f"Bearer {ZAI_API_KEY}",
    }

    payload = {
        "model": ZAI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 800,
    }

    last_error = None
    for attempt in range(1, 5):  # 4 tries
        try:
            resp = requests.post(ZAI_ENDPOINT, json=payload, headers=headers, timeout=timeout)
            status = resp.status_code

            if 200 <= status < 300:
                # success
                try:
                    j = resp.json()
                except ValueError:
                    return resp.text.strip()
                # typical choices handling
                if "choices" in j and len(j["choices"]) > 0:
                    choice = j["choices"][0]
                    if isinstance(choice.get("message"), dict):
                        return choice["message"].get("content", "").strip()
                    if "text" in choice:
                        return choice["text"].strip()
                # fallback shapes
                if "data" in j:
                    return str(j["data"])
                if "result" in j:
                    return str(j["result"])
                return str(j)

            # non-2xx: log and maybe retry
            body = resp.text
            print(f"[call_llm_zai] attempt {attempt} -> HTTP {status}. Response body:\n{body}\n")
            last_error = (status, body)
            if 400 <= status < 500 and status != 429:
                # client error, don't retry
                raise RuntimeError(f"Z.AI returned status {status}: {body}")
            # else backoff and retry
            backoff = min(2 ** attempt, 20)
            time.sleep(backoff)

        except requests.exceptions.RequestException as e:
            print(f"[call_llm_zai] attempt {attempt} -> network error: {e}")
            last_error = e
            time.sleep(min(2 ** attempt, 20))

    raise RuntimeError(f"Z.AI request failed after retries. Last error: {last_error}")

# ---------------------------
# Heuristic fallback
# ---------------------------
def heuristic_rag_fallback(latest_snapshots, retrieved_docs):
    """
    Simple transparent heuristic to produce BUY/SELL/HOLD if LLMs are unavailable.
    """
    # 1) 24h pct change
    pct_change = None
    for snap in reversed(latest_snapshots or []):
        if snap.get("source") == "coingecko":
            btc = snap.get("data", {}).get("bitcoin", {})
            if btc and "usd_24h_change" in btc:
                try:
                    pct_change = float(btc["usd_24h_change"])
                except Exception:
                    pct_change = None
                break

    # 2) momentum from binance_trade ticks
    trade_prices = []
    for snap in (latest_snapshots or []):
        if snap.get("source") == "binance_trade":
            tr = snap.get("data", {})
            price = tr.get("p") or tr.get("price")
            try:
                trade_prices.append(float(price))
            except Exception:
                pass
    momentum = None
    if len(trade_prices) >= 3:
        momentum = "up" if trade_prices[-1] > trade_prices[-3] else ("down" if trade_prices[-1] < trade_prices[-3] else "flat")

    # 3) naive news sentiment counts
    bullish_words = ["rally", "surge", "bull", "optimism", "gain", "uptrend", "positive", "buy"]
    bearish_words = ["dump", "sell", "crash", "drop", "bear", "loss", "plunge", "negative", "fear"]
    bulls = bears = 0
    for doc in (retrieved_docs or []):
        txt = (doc.get("text") or doc.get("summary") or "").lower()
        for w in bullish_words:
            if w in txt:
                bulls += 1
        for w in bearish_words:
            if w in txt:
                bears += 1

    # Score
    score = 0.0
    if pct_change is not None:
        score += (pct_change / 10.0)
    if momentum == "up":
        score += 0.5
    elif momentum == "down":
        score -= 0.5
    score += 0.3 * (bulls - bears)

    # Decision
    if score > 0.7:
        label = "BUY"
        conf = "high" if score > 1.2 else "medium"
    elif score < -0.7:
        label = "SELL"
        conf = "high" if score < -1.2 else "medium"
    else:
        label = "HOLD"
        conf = "low" if abs(score) < 0.4 else "medium"

    bullets = []
    if pct_change is not None:
        bullets.append(f"24h price change ~ {pct_change:.2f}% (CoinGecko).")
    if momentum:
        bullets.append(f"Recent trade tick momentum: {momentum}.")
    if bulls or bears:
        bullets.append(f"News signals — bullish mentions: {bulls}, bearish mentions: {bears}.")
    if not bullets:
        bullets = ["Insufficient market metadata; recommendation based on limited signals."]

    out = f"{label}\n\nRationale:\n"
    for b in bullets[:3]:
        out += f"- {b}\n"
    out += f"\nConfidence: {conf}\n\n(note: heuristic fallback — not financial advice.)"
    return out

# ---------------------------
# High-level wrapper (Z.AI only)
# ---------------------------
def call_llm_with_fallback(prompt: str, latest_snapshots=None, retrieved_docs=None):
    # Try Z.AI first
    try:
        ans = call_llm_zai(prompt)
        if ans:
            return ans
    except Exception as e:
        print("[ZAI ERROR]", e)

    # Final fallback: heuristic
    print("[FALLBACK] using local heuristic fallback.")
    return heuristic_rag_fallback(latest_snapshots or [], retrieved_docs or [])

# ---------------------------
# Runner
# ---------------------------
def run_rag_decision(latest_snapshots, vectorstore: VectorStore):
    query = "current market drivers for bitcoin"
    retrieved = vectorstore.search(query, k=5)

    # Debug prints
    print("[DEBUG] latest snapshots count:", len(latest_snapshots))
    if latest_snapshots:
        print("[DEBUG] latest example:", latest_snapshots[-1])
    print("[DEBUG] retrieved docs count:", len(retrieved))
    if retrieved:
        print("[DEBUG] retrieved sample text:", retrieved[0].get("text", "")[:200])

    prompt = build_prompt(latest_snapshots, retrieved)
    print("[bold]PROMPT->[/bold]\n", prompt[:2000], "...\n")

    llm_answer = call_llm_with_fallback(prompt, latest_snapshots=latest_snapshots, retrieved_docs=retrieved)
    print("[bold green]LLM / FALLBACK ANSWER[/bold green]\n", llm_answer)
    return llm_answer

# ---------------------------
# Main: seed vectorstore if empty, read latest snapshot file
# ---------------------------
if __name__ == "__main__":
    vs = VectorStore()

    # Seed vectorstore only if empty (prevents duplicate growth). Deduplicate identical texts.
    if len(vs.meta) == 0:
        sample_news = fetch_recent_articles(30)
        seen = set()
        docs = []
        for n in sample_news:
            text = ((n.get("title") or "") + " - " + (n.get("summary") or n.get("text", ""))).strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            docs.append({"text": text, "source": "news", "ts": n.get("published"), "fetched_at": n.get("fetched_at")})
        if docs:
            vs.add(docs)
            print(f"[seed] added {len(docs)} unique docs to vectorstore")
        else:
            print("[seed] no docs found to add to vectorstore")
    else:
        print(f"[vectorstore] already has {len(vs.meta)} docs; skipping seed.")

    # Load latest snapshot from file written by ingest_live.py
    latest = load_latest_from_file()

    # If file is missing, latest will be [] and the agent will still run (but with no snapshot)
    run_rag_decision(latest, vs)
