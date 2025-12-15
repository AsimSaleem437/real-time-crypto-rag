# ingest_live.py — improved: persist latest snapshot to file + basic WS reconnect
import asyncio
import json
import time
from collections import deque
from typing import Deque, Dict, Any
from pathlib import Path

import requests
import websockets
from rich import print

# File to persist latest snapshot (atomic writes)
LATEST_FILE = Path("latest_snapshot.json")

def persist_latest(snapshot, max_items: int = 200):
    """
    Persist a list of recent snapshots to latest_snapshot.json.
    Keeps at most `max_items` entries (default 200).
    """
    try:
        if LATEST_FILE.exists():
            try:
                data = json.loads(LATEST_FILE.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    data = [data]
            except Exception:
                data = []
        else:
            data = []

        data.append(snapshot)
        # keep only the last max_items
        data = data[-max_items:]

        tmp = LATEST_FILE.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f)
        tmp.replace(LATEST_FILE)
    except Exception as e:
        print("[persist_latest] error:", e)



# simple in-memory store (rotate maxlen)
LATEST_SNAPSHOTS: Deque[Dict[str, Any]] = deque(maxlen=1000)

COINGECKO_SIMPLE_PRICE = "https://api.coingecko.com/api/v3/simple/price"

async def poll_coingecko(ids: str = "bitcoin", vs_currency: str = "usd", interval: int = 10):
    """Poll CoinGecko every `interval` seconds for a lightweight price snapshot."""
    while True:
        try:
            resp = requests.get(
                COINGECKO_SIMPLE_PRICE,
                params={
                    "ids": ids,
                    "vs_currencies": vs_currency,
                    "include_24hr_change": "true",
                },
                timeout=10,
            )
            data = resp.json()
            snapshot = {
                "source": "coingecko",
                "timestamp": time.time(),
                "data": data,
            }
            LATEST_SNAPSHOTS.append(snapshot)
            persist_latest(snapshot)
            print("[green]CoinGecko snapshot saved[/green]")
        except Exception as e:
            print(f"[red]CoinGecko poll error:[/red] {e}")
        await asyncio.sleep(interval)

async def binance_ws(symbol: str = "btcusdt"):
    """Connect to Binance public WS for trade stream and save snapshots."""
    url = f"wss://stream.binance.com:9443/ws/{symbol}@trade"
    backoff = 1
    while True:
        try:
            async with websockets.connect(url) as ws:
                print(f"[blue]Connected to Binance WS for {symbol}[/blue]")
                backoff = 1  # reset backoff after successful connect
                async for msg in ws:
                    try:
                        trade = json.loads(msg)
                        snapshot = {
                            "source": "binance_trade",
                            "timestamp": time.time(),
                            "data": trade,
                        }
                        LATEST_SNAPSHOTS.append(snapshot)
                        persist_latest(snapshot)
                    except Exception as e:
                        print(f"[red]WS parse err:[/red] {e}")
        except Exception as e:
            print(f"[red]WebSocket connection error:[/red] {e}. Reconnecting in {backoff}s...")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)  # exponential backoff up to 30s

async def main():
    # run coingecko poll + binance ws concurrently
    await asyncio.gather(poll_coingecko(), binance_ws())

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("exiting")
