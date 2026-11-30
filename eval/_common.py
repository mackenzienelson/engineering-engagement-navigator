"""Shared helpers for the evaluation scripts."""
import json
import math
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
RESULTS = EVAL / "results"
QUERIES = EVAL / "queries.jsonl"

if str(ROOT) not in sys.path:  # so `python eval/<script>.py` can import the navigator package
    sys.path.insert(0, str(ROOT))


def load_queries(path=QUERIES):
    """queries.jsonl, skipping blank lines and // comment lines."""
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
            if line.strip() and not line.startswith("//")]


def percentile(values, p):
    """Nearest-rank percentile (p in 0..100) of a nonempty list."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]
