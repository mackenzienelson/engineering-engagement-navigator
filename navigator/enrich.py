"""Add resource metadata to every chunk: engagement category, college unit, contact, retrieval date.

Run: python -m navigator.enrich              writes data/chunks_enriched.json, then prints the check
     python -m navigator.enrich --check      the 30-record metadata check from the test plan
     python -m navigator.enrich --selfcheck

Fields added:
  engagement_category  one of CATEGORIES, judged per page by the LLM (navigator.llm) and
                       cached in data/enrichment_cache.json so each page is classified once
  college_unit         looked up from the page's host and path (UNITS below)
  contact              up to 3 emails / phone numbers found on the page; empty if none, never guessed
  retrieved_at         the git commit date of data/raw_pages.json. The scraper records no
                       crawl time, so this is the latest date that is known to be true.

Limitations: a category is a model judgment over the page's first ~120 words, and a
page about two things gets one label. The unit map is host/path based, not an org chart.
"""
import json
import re
import subprocess
import sys
from collections import Counter
from urllib.parse import urlparse

from navigator import config

CATEGORIES = ["recruiting", "research partnerships", "capstone sponsorship", "student organizations",
              "events", "giving", "employee education", "other"]
UNITS = [  # (host, path prefix, unit); first match wins
    ("lf.psu.edu", "", "Learning Factory"),
    ("career.engr.psu.edu", "", "Career Resources & Employer Relations"),
    ("www.me.psu.edu", "", "Department of Mechanical Engineering"),
    ("www.engr.psu.edu", "/research", "Office of Research"),
    ("www.engr.psu.edu", "/giving", "Development and Alumni Relations"),
    ("www.engr.psu.edu", "/alumni", "Development and Alumni Relations"),
    ("www.engr.psu.edu", "/ipac", "Industrial and Professional Advisory Council"),
    ("www.engr.psu.edu", "/partnership-opportunities", "Corporate Partnerships"),
    ("www.engr.psu.edu", "/academics", "Academic Affairs"),
    ("www.engr.psu.edu", "", "College of Engineering"),
]
# PSU access IDs are letters then digits (jjt5008, seb40). Flattened HTML can glue a job title
# or phone number onto an ID ("Consultant814-865-4740drs199@psu.edu"), so match from the letters.
EMAIL = re.compile(r"[a-z]+\d{0,5}@psu\.edu", re.I)
PHONE = re.compile(r"814[-.]\d{3}[-.]\d{4}")
MAX_CONTACTS = 3
PAGES_PER_CALL = 10
WORDS_PER_PAGE = 120
REQUIRED_FIELDS = ["title", "engagement_category", "college_unit", "url", "retrieved_at"]


def unit_for(url):
    parsed = urlparse(url)
    return next((unit for host, prefix, unit in UNITS
                 if parsed.netloc == host and parsed.path.startswith(prefix)), "College of Engineering")


def contacts_for(content):
    return list(dict.fromkeys(EMAIL.findall(content) + PHONE.findall(content)))[:MAX_CONTACTS]


def scrape_commit_date(path=config.RAW_PAGES):
    try:
        result = subprocess.run(["git", "log", "-1", "--format=%cI", "--", str(path)],
                                capture_output=True, text=True, check=True, cwd=config.ROOT)
        return result.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def categorize(pages, llm=None, cache_path=config.ENRICHMENT_CACHE):
    """{url: category} for every page, asking the model only about pages not yet cached."""
    cache = json.loads(cache_path.read_text(encoding="utf8")) if cache_path.exists() else {}
    todo = [p for p in pages if p["url"] not in cache]
    if not todo:
        return cache
    if llm is None:
        from navigator.llm import chat as llm

    for i in range(0, len(todo), PAGES_PER_CALL):
        batch = todo[i:i + PAGES_PER_CALL]
        listing = "\n\n".join(
            f"{j}. TITLE: {p['title']}\nURL: {p['url']}\nTEXT: {' '.join(p['content'].split()[:WORDS_PER_PAGE])}"
            for j, p in enumerate(batch, 1))
        prompt = (f"Classify each page by which outside-organization need it serves. "
                  f"Categories: {', '.join(CATEGORIES)}.\n"
                  f"Reply with one line per page: `<number>: <category>` using the exact category names.\n\n{listing}")
        reply = llm([{"role": "user", "content": prompt}], max_tokens=1500)
        labels = dict(re.findall(r"(\d+)\s*[:.)]\s*([a-z ]+)", reply.lower()))
        for j, page in enumerate(batch, 1):
            label = labels.get(str(j), "other").strip()
            cache[page["url"]] = label if label in CATEGORIES else "other"
        print(f"categorized {min(i + PAGES_PER_CALL, len(todo))}/{len(todo)}", file=sys.stderr)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf8")
    return cache


def enrich(chunks, pages, categories, retrieved_at):
    by_url = {p["url"]: p for p in pages}
    for chunk in chunks:
        url = chunk["url"]
        chunk["engagement_category"] = categories.get(url, "other")
        chunk["college_unit"] = unit_for(url)
        chunk["contact"] = contacts_for(by_url[url]["content"]) if url in by_url else []
        chunk["retrieved_at"] = retrieved_at
    return chunks


def check(chunks, n=30):
    """The test plan's check: every required field present on the first `n` unique documents."""
    seen, rows = set(), []
    for chunk in chunks:
        if chunk["document_id"] not in seen:
            seen.add(chunk["document_id"])
            rows.append(chunk)
            if len(rows) == n:
                break

    print(f"{'#':>2} {'title':40} {'category':22} {'unit':38} contact")
    for i, c in enumerate(rows, 1):
        print(f"{i:>2} {c['title'][:40]:40} {c['engagement_category']:22} {c['college_unit'][:38]:38} "
              f"{', '.join(c['contact']) or '-'}")
    complete = sum(all(c.get(f) not in (None, "", []) for f in REQUIRED_FIELDS) for c in rows)
    with_contact = sum(1 for c in rows if c["contact"])
    print(f"\n{complete}/{len(rows)} records have {', '.join(REQUIRED_FIELDS)}; "
          f"{with_contact}/{len(rows)} have a contact found on the page (none guessed)")
    print("category counts:", dict(Counter(c["engagement_category"] for c in rows)))


def _selfcheck():
    import tempfile
    from pathlib import Path

    assert unit_for("https://lf.psu.edu/sponsors/sponsor-a-project/") == "Learning Factory"
    assert unit_for("https://www.engr.psu.edu/giving/staff.aspx") == "Development and Alumni Relations"
    assert unit_for("https://www.engr.psu.edu/") == "College of Engineering"
    assert contacts_for("Email jjt5008@psu.edu or call 814-863-1229, again jjt5008@psu.edu") == \
        ["jjt5008@psu.edu", "814-863-1229"]
    assert contacts_for("HR Consultant814-865-4740drs199@psu.edu") == ["drs199@psu.edu", "814-865-4740"]

    fake_llm = lambda messages, **kw: "1: giving\n2: banana"
    pages = [{"url": "u1", "title": "t", "content": "x"}, {"url": "u2", "title": "t", "content": "x"}]
    with tempfile.TemporaryDirectory() as tmp:  # never touch the real cache
        assert categorize(pages, fake_llm, Path(tmp) / "cache.json") == {"u1": "giving", "u2": "other"}
    print("selfcheck ok")


def main():
    if "--selfcheck" in sys.argv:
        return _selfcheck()
    if "--check" in sys.argv:
        return check(json.loads(config.CHUNKS_ENRICHED.read_text(encoding="utf8")))

    chunks = json.loads(config.CHUNKS.read_text(encoding="utf8"))
    pages = json.loads(config.CLEAN_PAGES.read_text(encoding="utf8"))
    categories = categorize(pages)
    enriched = enrich(chunks, pages, categories, scrape_commit_date())
    config.CHUNKS_ENRICHED.write_text(json.dumps(enriched, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"wrote {config.CHUNKS_ENRICHED.name} ({len(enriched)} chunks); "
          f"category counts: {dict(Counter(categories.values()))}")
    check(enriched)


if __name__ == "__main__":
    main()
