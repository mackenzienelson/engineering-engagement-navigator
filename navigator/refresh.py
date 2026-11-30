"""Freshness check: re-fetch every indexed page and report what changed since the last run.

Run: python -m navigator.refresh               check, write data/freshness.json, exit 1 if a rebuild is needed
     python -m navigator.refresh --dry-run     check only, write nothing
     python -m navigator.refresh --rebuild     on change: re-run scraper -> clean -> chunk -> index
     python -m navigator.refresh --selfcheck

Exit codes: 0 nothing changed (or --rebuild succeeded) · 1 pages changed or removed (rebuild needed)
            2 fetch errors only (retry later) · 3 precondition failed (missing input, or scraper deps for --rebuild)

How change detection works:
- Each page's text is extracted with a standard-library HTML parser using the
  scraper's element rules (drop nav/header/footer/script/style, keep p/h1-h3/li)
  and hashed. That text differs slightly from BeautifulSoup's, so this script
  keeps its own baseline in freshness.json instead of comparing with the
  cleaner's hashes. The first run records a baseline for every page (and already
  catches removed and redirected pages); content changes are detected from the
  second run on.
- A navigation-only edit is reported as unchanged, by design. A site-wide
  template change will mark every page changed and trigger one full rebuild.
- A rebuild re-runs the whole pipeline: indexing is a full rebuild with an
  atomic swap, so there is no partial-update path.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
from importlib.util import find_spec
from pathlib import Path

from navigator import config

USER_AGENT = "Mozilla/5.0 (compatible; PSU-Engagement-Navigator freshness check)"
SKIP_TAGS = {"nav", "header", "footer", "script", "style", "noscript"}
KEEP_TAGS = {"p", "h1", "h2", "h3", "li"}
REBUILD_STEPS = [
    ["-m", "navigator.scraper"],
    ["-m", "navigator.clean"],
    ["-m", "navigator.chunk"],
    ["-m", "navigator.vector_search", "index"],
]
STATUSES = ("unchanged", "changed", "removed", "error", "baseline")


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip_depth = self.keep_depth = 0
        self.in_title = False
        self.title, self.parts, self.buffer = "", [], []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag in KEEP_TAGS and not self.skip_depth:
            self.keep_depth += 1

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag == "title":
            self.in_title = False
        elif tag in KEEP_TAGS and self.keep_depth:
            self.keep_depth -= 1
            if self.buffer:
                self.parts.append(" ".join(self.buffer))
                self.buffer = []

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif self.keep_depth and not self.skip_depth and data.strip():
            self.buffer.append(data.strip())


def extract(html):
    """(title, content) using the scraper's element rules."""
    parser = _TextExtractor()
    parser.feed(html)
    return parser.title.strip(), " ".join(parser.parts)


def page_hash(content):
    return hashlib.sha256(re.sub(r"\s+", " ", content).strip().encode()).hexdigest()


def fetch(url, timeout=20):
    """(status, html, final_url). Status 0 means a network error, after one retry."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read().decode("utf8", "replace"), response.geturl()
        except urllib.error.HTTPError as error:
            return error.code, "", url
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt:
                return 0, "", url


def _same_url(a, b):
    return (a or "").rstrip("/") == (b or "").rstrip("/")


def classify(status, final_url, url, new_hash, prev_hash, prev_final=None):
    if status in (404, 410):
        return "removed"
    if status == 0 or status >= 400:
        return "error"
    if not _same_url(final_url, url) and not _same_url(final_url, prev_final):
        return "changed"  # a new redirect; one already on record is judged by its content
    if prev_hash is None:
        return "baseline"
    return "unchanged" if new_hash == prev_hash else "changed"


def check(urls, manifest, fetch=fetch, workers=8):
    """{url: {sha256, last_checked, last_changed, status[, final_url]}}"""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    previous = manifest.get("pages", {})

    def check_one(url):
        prev = previous.get(url, {})
        status, html, final_url = fetch(url)
        new_hash = page_hash(extract(html)[1]) if html else prev.get("sha256")
        kind = classify(status, final_url, url, new_hash, prev.get("sha256"), prev.get("final_url"))
        entry = {"sha256": new_hash, "last_checked": now, "status": kind,
                 "last_changed": now if kind in ("changed", "baseline") else prev.get("last_changed")}
        if not _same_url(final_url, url):
            entry["final_url"] = final_url
        return url, entry

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(check_one, urls))


def report(pages):
    counts = dict.fromkeys(STATUSES, 0)
    for entry in pages.values():
        counts[entry["status"]] += 1
    print(f"checked {len(pages)}: " + "  ".join(f"{k} {v}" for k, v in counts.items()))
    for url, entry in sorted(pages.items(), key=lambda kv: kv[1]["status"]):
        if entry["status"] not in ("unchanged", "baseline"):
            redirect = f"  -> {entry['final_url']}" if entry.get("final_url") else ""
            print(f"  {entry['status']:9} {url}{redirect}")
    return counts


def rebuild():
    if not find_spec("bs4") or not find_spec("requests"):
        print("Rebuild needs the scraper's dependencies: pip install -r requirements-scraper.txt", file=sys.stderr)
        sys.exit(3)
    for step in REBUILD_STEPS:
        print("+ python", " ".join(step), flush=True)
        subprocess.run([sys.executable, *step], cwd=config.ROOT, check=True)


def _selfcheck():
    page = lambda body, nav="menu": (f"<html><head><title>T</title></head>"
                                     f"<body><nav>{nav}</nav><p>{body}</p></body></html>")
    responses = {"u1": (200, page("same"), "u1"), "u2": (200, page("edited body"), "u2"),
                 "u3": (200, page("same", nav="new menu"), "u3"), "u4": (404, "", "u4"),
                 "u5": (0, "", "u5"), "u6": (200, page("same"), "u6/moved")}
    fake_fetch = lambda url, timeout=0: responses[url]

    first = check(list(responses), {}, fetch=fake_fetch, workers=2)
    assert first["u1"]["status"] == "baseline" and first["u4"]["status"] == "removed"
    assert first["u5"]["status"] == "error"
    assert first["u6"]["status"] == "changed" and first["u6"]["final_url"] == "u6/moved"

    manifest = {"pages": {u: {**e, "sha256": page_hash("same")} for u, e in first.items()}}
    second = check(["u1", "u2", "u3", "u6"], manifest, fetch=fake_fetch, workers=2)
    assert second["u1"]["status"] == "unchanged"
    assert second["u2"]["status"] == "changed"
    assert second["u3"]["status"] == "unchanged"  # a nav-only edit doesn't count
    assert second["u6"]["status"] == "unchanged"  # a redirect already on record isn't a change
    assert extract(page("x")) == ("T", "x")
    print("selfcheck ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=config.CLEAN_PAGES)
    parser.add_argument("--manifest", type=Path, default=config.FRESHNESS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        return _selfcheck()
    if not args.input.exists():
        print(f"Missing {args.input}", file=sys.stderr)
        sys.exit(3)

    urls = sorted({page["url"] for page in json.loads(args.input.read_text(encoding="utf8"))})
    manifest = json.loads(args.manifest.read_text(encoding="utf8")) if args.manifest.exists() else {}
    pages = check(urls, manifest)
    counts = report(pages)
    stale = counts["changed"] + counts["removed"]

    rebuilt = bool(stale and args.rebuild)
    if rebuilt:
        rebuild()  # raises on failure, so the manifest is only written once the index matches it
    if not args.dry_run:
        args.manifest.write_text(json.dumps({"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                             "pages": pages}, indent=1), encoding="utf8")
        print(f"wrote {args.manifest.name}")
    sys.exit(0 if rebuilt else 1 if stale else 2 if counts["error"] else 0)


if __name__ == "__main__":
    main()
