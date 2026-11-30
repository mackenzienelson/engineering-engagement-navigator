"""Paths and environment settings shared by every module.

All paths are absolute (anchored at the repository root), so the scripts work
no matter which directory they are run from.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
RAW_PAGES = DATA / "raw_pages.json"            # scraper output, never modified downstream
CLEAN_PAGES = DATA / "clean_pages.json"        # boilerplate removed, with a per-page audit
CHUNKS = DATA / "chunks.json"                  # ~200-word overlapping chunks with provenance
CHUNKS_ENRICHED = DATA / "chunks_enriched.json"  # chunks + category, unit, contact, date
ENRICHMENT_CACHE = DATA / "enrichment_cache.json"
FRESHNESS = DATA / "freshness.json"

DB = ROOT / "vector_db"                        # local Chroma index (git-ignored, rebuilt per machine)
WEB = ROOT / "web"                             # static front end served by navigator.server
QUERY_LOG = ROOT / "query_log.jsonl"           # every served question (git-ignored)


def load_dotenv(path=ROOT / ".env"):
    """Load KEY=VALUE lines from .env. Real environment variables always win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
