"""Corpus building (Wikipedia) and loading."""
import json
import time
from pathlib import Path

import requests

API = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks API clients to identify themselves; the repo URL serves as contact info.
HEADERS = {"User-Agent": "cs410-music-search/0.1 (https://github.com/ctian12/music-search)"}


def fetch_article(title: str, session: requests.Session) -> tuple[str, str] | None:
    """Return (resolved_title, plain_text) or None if the page is missing."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "redirects": 1,
        "titles": title,
    }
    resp = session.get(API, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    pages = resp.json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract"):
        return None
    return page["title"], page["extract"]


def build_corpus(seed_path: str, out_path: str, min_chars: int = 1500, delay: float = 0.3) -> None:
    titles = [t.strip() for t in Path(seed_path).read_text().splitlines()
              if t.strip() and not t.startswith("#")]
    session = requests.Session()
    seen, docs, missing, short = set(), [], [], []
    for i, title in enumerate(titles, 1):
        got = fetch_article(title, session)
        if got is None:
            missing.append(title)
        else:
            resolved, text = got
            if resolved in seen:
                continue
            seen.add(resolved)
            if len(text) < min_chars:
                short.append(resolved)
            else:
                docs.append({"id": len(docs), "title": resolved, "text": text})
        print(f"[{i}/{len(titles)}] {title}", flush=True)
        time.sleep(delay)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print(f"\nWrote {len(docs)} documents to {out_path}")
    if missing:
        print("Missing (fix the title in the seed file):", missing)
    if short:
        print(f"Skipped as too short (<{min_chars} chars):", short)


def load_corpus(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
