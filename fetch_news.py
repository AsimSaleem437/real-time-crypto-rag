import feedparser
import datetime
from typing import List, Dict
from rich import print
from bs4 import BeautifulSoup

RSS_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://cryptonews.com/feed/",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
]
def clean_html(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    return " ".join(soup.stripped_strings)

def fetch_recent_articles(max_items: int = 50):
    items = []
    for url in RSS_FEEDS:
        d = feedparser.parse(url)
        for entry in d.entries[:20]:
            title = entry.get("title", "")
            summary = entry.get("summary", entry.get("description", ""))
            clean_summary = clean_html(summary)
            link = entry.get("link")
            published = entry.get("published", "")
            items.append({
                "title": title,
                "summary": clean_summary,
                "link": link,
                "published": published,
                "fetched_at": datetime.datetime.utcnow().isoformat(),
            })
    return items[:max_items]


if __name__ == "__main__":
    arts = fetch_recent_articles(10)
    print(f"fetched {len(arts)} articles")
    for a in arts:
        print(a["title"])
