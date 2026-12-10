"""Reproducible acquisition script for Uganda mobile money & financial inclusion text corpus."""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib import robotparser

import pandas as pd
import requests
from bs4 import BeautifulSoup

SEED = 42
USER_AGENT = "UCU-MSDS-Academic-Research/1.0 (+educational-project)"
HEADERS = {"User-Agent": USER_AGENT}
REQUEST_PAUSE_SEC = 1.0

ROOT_DIR = Path(__file__).resolve().parent.parent
SUPPORT_DIR = ROOT_DIR / "Supporting files"
METADATA_PATH = SUPPORT_DIR / "collection_metadata.json"
OUTPUT_TEXT_CSV = ROOT_DIR / "B38630_B38626_text.csv"

WP_SOURCES = [
    {
        "source": "The Independent Uganda",
        "base_url": "https://www.independent.co.ug",
        "api_url": "https://www.independent.co.ug/wp-json/wp/v2/posts",
        "robots_url": "https://www.independent.co.ug/robots.txt",
        "max_per_source": 240,
    },
    {
        "source": "The Observer Uganda",
        "base_url": "https://observer.ug",
        "api_url": "https://observer.ug/wp-json/wp/v2/posts",
        "robots_url": "https://observer.ug/robots.txt",
        "max_per_source": 240,
    },
]

SEARCH_TERMS = [
    "mobile money",
    "Airtel Money",
    "MTN MoMo",
    "financial inclusion",
    "agent banking",
]

RSS_QUERIES = [
    '"mobile money" Uganda',
    '"MTN MoMo" OR "Airtel Money" Uganda',
    '"financial inclusion" Uganda',
]

RELEVANCE_PATTERN = re.compile(
    r"\b(mobile\s+money|momo|airtel\s+money|financial\s+inclusion|mobile\s+banking|"
    r"agent\s+banking|fintech|e-money|digital\s+payment|digital\s+financial|cashless)\b",
    flags=re.IGNORECASE,
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?256|0)\s*(?:7\d{2}|3\d{2}|4\d{2})[\s-]?\d{3}[\s-]?\d{3}|\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}")
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,30}\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_robots(robots_url: str, target_path: str) -> dict:
    rp = robotparser.RobotFileParser()
    try:
        resp = requests.get(robots_url, headers=HEADERS, timeout=20)
        status = resp.status_code
        if status == 200:
            rp.parse(resp.text.splitlines())
            allowed = rp.can_fetch(USER_AGENT, target_path)
        else:
            allowed = True
        return {"robots_url": robots_url, "status_code": status, "allowed_api": bool(allowed)}
    except Exception as exc:
        return {"robots_url": robots_url, "status_code": None, "allowed_api": False, "error": str(exc)}


def clean_html_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(" ", strip=True)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def deidentify_text(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL_REMOVED]", text)
    text = PHONE_RE.sub("[PHONE_REMOVED]", text)
    text = HANDLE_RE.sub("[HANDLE_REMOVED]", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", ""))


def fetch_wp_source(cfg: dict) -> list[dict]:
    records: list[dict] = []
    seen_urls: set[str] = set()
    max_items = cfg["max_per_source"]

    for term in SEARCH_TERMS:
        if len(records) >= max_items:
            break
        page = 1
        while page <= 4 and len(records) < max_items:
            params = {
                "search": term,
                "per_page": 50,
                "page": page,
                "_fields": "id,date,link,title,content,excerpt",
            }
            try:
                resp = requests.get(cfg["api_url"], params=params, headers=HEADERS, timeout=25)
            except requests.RequestException as exc:
                print(f"[{cfg['source']}] Request error on '{term}' page {page}: {exc}")
                break

            if resp.status_code == 400:
                break
            if resp.status_code != 200:
                print(f"[{cfg['source']}] HTTP {resp.status_code} on '{term}' page {page}")
                break

            posts = resp.json()
            if not posts:
                break

            for post in posts:
                url = post.get("link", "")
                c_url = canonical_url(url)
                if not c_url or c_url in seen_urls:
                    continue
                title = clean_html_text(post.get("title", {}).get("rendered", ""))
                body = clean_html_text(post.get("content", {}).get("rendered", ""))
                if len(body.split()) < 40:
                    continue
                combined = f"{title} {body}"
                if not RELEVANCE_PATTERN.search(combined):
                    continue

                seen_urls.add(c_url)
                pub_raw = str(post.get("date", ""))[:10]
                clean_title = deidentify_text(title)
                clean_body = deidentify_text(body)
                records.append(
                    {
                        "source": cfg["source"],
                        "doc_type": "full_article",
                        "published_date": pub_raw,
                        "title": clean_title,
                        "url": c_url,
                        "text": clean_body,
                    }
                )
                if len(records) >= max_items:
                    break

            total_pages = int(resp.headers.get("X-WP-TotalPages", "1"))
            if page >= total_pages:
                break
            page += 1
            time.sleep(REQUEST_PAUSE_SEC)

        time.sleep(REQUEST_PAUSE_SEC)

    print(f"Collected {len(records)} relevant full articles from {cfg['source']}")
    return records


def fetch_google_news_rss() -> list[dict]:
    records: list[dict] = []
    for query in RSS_QUERIES:
        q_enc = urllib.parse.quote(query)
        rss_url = f"https://news.google.com/rss/search?q={q_enc}&hl=en-UG&gl=UG&ceid=UG:en"
        try:
            resp = requests.get(rss_url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception as exc:
            print(f"[Google News RSS] Error for '{query}': {exc}")
            continue

        for item in root.findall("./channel/item"):
            raw_title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            src_el = item.find("source")
            outlet = src_el.text.strip() if src_el is not None and src_el.text else "Unknown"

            pub_date = ""
            if pub_raw:
                try:
                    pub_date = parsedate_to_datetime(pub_raw).date().isoformat()
                except Exception:
                    pub_date = pub_raw[:10]

            # Strip trailing " - Outlet" from Google News title when duplicating source
            clean_title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip() or raw_title
            clean_title = deidentify_text(clean_title)
            if not RELEVANCE_PATTERN.search(clean_title):
                continue

            records.append(
                {
                    "source": f"Google News RSS ({outlet})",
                    "doc_type": "rss_headline",
                    "published_date": pub_date,
                    "title": clean_title,
                    "url": link,
                    "text": clean_title,
                }
            )
        time.sleep(REQUEST_PAUSE_SEC)

    print(f"Collected {len(records)} relevant headline items from Google News RSS")
    return records


def main() -> None:
    robots_log = []
    all_records: list[dict] = []

    for cfg in WP_SOURCES:
        rb = check_robots(cfg["robots_url"], cfg["api_url"])
        robots_log.append(rb)
        print(f"robots.txt check for {cfg['source']}: {rb}")
        if rb.get("allowed_api"):
            all_records.extend(fetch_wp_source(cfg))
        else:
            print(f"Skipping {cfg['source']} due to robots.txt restriction.")

    all_records.extend(fetch_google_news_rss())

    df = pd.DataFrame(all_records)
    if df.empty:
        raise RuntimeError("No text documents were collected.")

    df["title_norm"] = df["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["url"]).drop_duplicates(subset=["title_norm"]).drop(columns=["title_norm"]).reset_index(drop=True)
    df["word_count"] = df["text"].str.split().str.len()
    df.insert(0, "doc_id", [f"TXT_{i + 1:04d}" for i in range(len(df))])

    full_article_count = int((df["doc_type"] == "full_article").sum())
    print(f"Final deduplicated corpus: {len(df)} docs ({full_article_count} full articles, {len(df) - full_article_count} RSS headlines)")
    print("Breakdown by doc_type:", df["doc_type"].value_counts().to_dict())

    if len(df) < 350 or full_article_count < 300:
        raise RuntimeError(f"Insufficient text corpus size: total={len(df)}, full_articles={full_article_count}")

    df.to_csv(OUTPUT_TEXT_CSV, index=False, encoding="utf-8")
    text_sha256 = sha256_file(OUTPUT_TEXT_CSV)
    print(f"Wrote {OUTPUT_TEXT_CSV} ({len(df):,} rows)")

    metadata: dict = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    metadata["text"] = {
        "collection_utc": datetime.now(timezone.utc).isoformat(),
        "output_file": OUTPUT_TEXT_CSV.name,
        "output_sha256": text_sha256,
        "total_docs": int(len(df)),
        "full_articles": full_article_count,
        "rss_headlines": int((df["doc_type"] == "rss_headline").sum()),
        "wp_source_counts": {k: int(v) for k, v in df[df["doc_type"] == "full_article"]["source"].value_counts().to_dict().items()},
        "robots_checks": robots_log,
        "deidentification": "Regex-scrubbed emails ([EMAIL_REMOVED]), phone numbers ([PHONE_REMOVED]), and @handles ([HANDLE_REMOVED]); excluded author/commenter metadata.",
        "license_note": "Public Ugandan news articles accessed via open WordPress REST APIs respecting robots.txt and 1.0s rate limits, plus Google News RSS headlines (metadata only; no scraping of restricted publisher pages). Academic research use with source attribution.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Updated {METADATA_PATH}")


if __name__ == "__main__":
    main()
