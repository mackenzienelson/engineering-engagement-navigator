"""Crawl the public Penn State Engineering pages that the Navigator answers from.

Run: python -m navigator.scraper [--max-pages 100] [--output data/raw_pages.json]
Requires: pip install -r requirements-scraper.txt

Breadth-first crawl from a fixed set of seed pages, staying on the seeds' own
domains and skipping binary files. For each page it keeps the <title> and the
text of p/h1/h2/h3/li elements outside nav/header/footer/script/style.
Waits one second between requests to be polite to the university's servers.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse

from navigator import config

SEEDS = [
    "https://www.engr.psu.edu/partnership-opportunities/index.aspx",
    "https://career.engr.psu.edu/index.aspx",
    "https://www.engr.psu.edu/academics/organizations.aspx",
    "https://lf.psu.edu/sponsors/sponsor-a-project/",
    "https://www.engr.psu.edu/research/index.aspx",
    "https://www.me.psu.edu/industry/index.aspx",
]
SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".mp4", ".zip", ".docx")
DROP_ELEMENTS = ["nav", "footer", "header", "script", "style"]
TEXT_ELEMENTS = ["p", "h1", "h2", "h3", "li"]
MIN_CONTENT_CHARS = 50
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def extract_page(html):
    """(title, content) using the element rules above."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for element in soup(DROP_ELEMENTS):
        element.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else "No Title"
    content = " ".join(tag.get_text(strip=True) for tag in soup.find_all(TEXT_ELEMENTS))
    return title, content, soup


def crawl(seed_urls, max_pages=100, delay=1.0):
    import requests

    allowed_domains = {urlparse(url).netloc for url in seed_urls}
    queue = deque(seed_urls)
    queued = set(seed_urls)        # everything ever added, so a URL is enqueued once
    visited = set()
    pages = []

    print(f"Crawling from {len(seed_urls)} seeds on: {', '.join(sorted(allowed_domains))}\n")
    while queue and len(visited) < max_pages:
        url = queue.popleft()
        print(f"[{len(visited) + 1}/{max_pages}] {url}")
        visited.add(url)
        try:
            response = requests.get(url, headers=HEADERS, timeout=10)
        except requests.exceptions.RequestException as error:
            print(f"  -> failed: {error}")
            continue
        if response.status_code != 200:
            continue

        title, content, soup = extract_page(response.text)
        if len(content) > MIN_CONTENT_CHARS:
            pages.append({"url": url, "title": title, "content": content})

        for link in soup.find_all("a", href=True):
            target = urljoin(url, link["href"]).split("#")[0]
            if (urlparse(target).netloc in allowed_domains
                    and target not in queued
                    and not target.lower().endswith(SKIP_EXTENSIONS)):
                queue.append(target)
                queued.add(target)
        time.sleep(delay)
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--output", type=Path, default=config.RAW_PAGES)
    args = parser.parse_args()

    pages = crawl(SEEDS, max_pages=args.max_pages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pages, ensure_ascii=False, indent=4), encoding="utf-8")
    print(f"\nScraped {len(pages)} pages -> {args.output}")


if __name__ == "__main__":
    main()
