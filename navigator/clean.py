"""Remove the repeated site navigation and footer text from the scraped pages.

Run: python -m navigator.clean [input] [--output data/clean_pages.json]

The rules target templates observed on these specific Penn State sites, not
arbitrary websites. A page whose layout isn't recognized is left unchanged and
flagged for review instead of being trimmed by guesswork. Every page gets a
`cleaning` audit (original hash, word counts, changes, warnings), and the raw
scrape is never overwritten.

Limitation: the scrape is flattened text, so lost links, heading boundaries,
and joined words can't be recovered here; that needs HTML-aware extraction.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from navigator import config

RULES_VERSION = 1

# Per-site text that ends the repeated navigation header.
NAV_PREFIX_ENDS = {
    "career.engr.psu.edu": "ABET Data Connect ",
    "www.me.psu.edu": "Quick Links Events Facebook Twitter ",
}
NAV_MARKER = "Search this site"   # must appear before the prefix end, or the page is left alone
NAV_MAX_CHARS = 8000              # a header longer than this is probably not the header

# Text that starts the repeated footer; everything from the earliest match on is dropped.
FOOTER_MARKERS = (
    "Connect with Us Communications Development and Alumni Relations Facilities Finance Human Resources",
    "Privacy and Legal Statements Accessibility University Hotlines Email Webmaster",
    "Privacy and Legal Statements University Hotlines Email Webmaster",
)


def require_page_fields(page, label="Every page"):
    if not isinstance(page, dict):
        raise ValueError(f"{label} must be an object.")
    for field in ("url", "title", "content"):
        if not isinstance(page.get(field), str) or not page[field].strip():
            raise ValueError(f"{label} needs a nonempty {field}.")


def clean_page(page):
    require_page_fields(page)
    original = re.sub(r"\s+", " ", page["content"]).strip()
    text = original
    changes, warnings = [], []

    prefix_end = NAV_PREFIX_ENDS.get(urlsplit(page["url"]).hostname)
    if prefix_end:
        boundary = text.find(prefix_end)
        if 0 <= boundary < NAV_MAX_CHARS and NAV_MARKER in text[:boundary]:
            text = text[boundary + len(prefix_end):].strip()
            changes.append("Removed repeated site navigation prefix")
        else:
            warnings.append("Expected navigation layout not recognized; review page")

    footer_starts = [text.find(m) for m in FOOTER_MARKERS if m in text]
    if footer_starts:
        text = text[:min(footer_starts)].strip()
        changes.append("Removed repeated footer and site contact block")

    if not text:
        text, changes = original, []
        warnings.append("Cleaning would remove all text; original retained")
    if "Search this siteSearch Penn State" in text:
        warnings.append("Navigation text remains")

    return {**page, "content": text, "cleaning": {
        "rules_version": RULES_VERSION,
        "original_content_sha256": hashlib.sha256(page["content"].encode()).hexdigest(),
        "original_words": len(original.split()),
        "cleaned_words": len(text.split()),
        "changes": changes,
        "warnings": warnings,
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, nargs="?", default=config.RAW_PAGES)
    parser.add_argument("--output", type=Path, default=config.CLEAN_PAGES)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Keep the original scrape; choose a different output.")

    try:
        pages = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(pages, list) or not pages:
            raise ValueError("Expected a nonempty list of pages.")
        cleaned = [clean_page(page) for page in pages]
        args.output.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

    before = sum(p["cleaning"]["original_words"] for p in cleaned)
    after = sum(p["cleaning"]["cleaned_words"] for p in cleaned)
    print(f"Pages: {len(cleaned)}; words before: {before}; words after: {after}")
    print(f"Saved {args.output}. Original scrape preserved.")
    for page in cleaned:
        for warning in page["cleaning"]["warnings"]:
            print(f"Review: {page['url']}: {warning}")


if __name__ == "__main__":
    main()
