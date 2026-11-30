"""Retrieval evaluation: is a relevant page in the top 3? (requirement R4: >= 85% of queries)

Runs every query in queries.jsonl through navigator.hybrid_search.retrieve and
reports hit@3 and mean reciprocal rank (MRR). Out-of-scope queries (no expected
URLs) aren't counted here; claims.py scores those as refusals.

Run from the repo root with the index built:
    python eval/run_eval.py                    prints hit@3 and MRR, writes eval/results/results.csv
    python eval/run_eval.py --min-hit3 0.85    exit 1 below the threshold (used by CI)
    python eval/run_eval.py --selfcheck

Relevance is a URL match against the hand-labeled expected_urls in queries.jsonl,
so a relevant page missing from the labels counts as a miss. Edit the labels and re-run.
"""
import argparse
import csv
import sys

from _common import RESULTS, ROOT, load_queries

K = 3
TARGET = 0.85


def search(query, k=K):
    from navigator.hybrid_search import retrieve
    return [{"urls": [s["url"] for s in r["sources"]], "title": r["title"]}
            for r in retrieve(query, ROOT / "vector_db", k)]


def normalize_url(url):
    url = url.strip().lower().split("#")[0].split("?")[0]
    url = url.replace("http://", "https://").replace("https://www.", "https://")
    return url.rstrip("/")


def score(rows, search_fn=search, k=K):
    """Returns (per-query rows, hit@k, MRR, number of in-scope queries)."""
    out, hits, reciprocal_ranks = [], 0, 0.0
    in_scope = sum(1 for r in rows if r["expected_urls"])
    for row in rows:
        results = search_fn(row["query"], k)
        expected = {normalize_url(u) for u in row["expected_urls"]}
        rank = next((i for i, r in enumerate(results, 1) if expected & {normalize_url(u) for u in r["urls"]}), None)
        if expected:
            hits += rank is not None
            reciprocal_ranks += 1 / rank if rank else 0
        out.append({"id": row["id"], "category": row["category"], "query": row["query"],
                    "hit_rank": rank or "", "top_titles": " | ".join(r["title"] for r in results)})
    if not in_scope:
        return out, 0.0, 0.0, 0
    return out, hits / in_scope, reciprocal_ranks / in_scope, in_scope


def per_category(out):
    totals = {}
    for row in out:
        if row["category"] != "out-of-scope":
            hit, total = totals.get(row["category"], (0, 0))
            totals[row["category"]] = (hit + bool(row["hit_rank"]), total + 1)
    return totals


def _selfcheck():
    fake = lambda q, k: [{"urls": ["https://lf.psu.edu/sponsors/sponsor-a-project/"], "title": "a"},
                         {"urls": ["https://x.psu.edu/other"], "title": "b"}]
    rows = [{"id": 1, "category": "s", "query": "a", "expected_urls": ["http://www.lf.psu.edu/sponsors/sponsor-a-project"]},
            {"id": 2, "category": "s", "query": "b", "expected_urls": ["https://psu.edu/missing"]},
            {"id": 3, "category": "out-of-scope", "query": "c", "expected_urls": []}]
    out, hit3, mrr, n = score(rows, fake)
    assert n == 2 and out[0]["hit_rank"] == 1 and out[1]["hit_rank"] == "" and out[2]["hit_rank"] == ""
    assert abs(hit3 - 0.5) < 1e-9 and abs(mrr - 0.5) < 1e-9 and per_category(out) == {"s": (1, 2)}
    assert len(load_queries()) >= 35
    print("selfcheck ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--min-hit3", type=float, help="exit with an error below this hit@3")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        return _selfcheck()

    out, hit3, mrr, n = score(load_queries())
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)

    print(f"in-scope queries: {n}   hit@{K}: {hit3:.1%}   MRR: {mrr:.3f}   "
          f"target: {TARGET:.0%}   {'PASS' if hit3 >= TARGET else 'FAIL'}")
    for category, (hit, total) in per_category(out).items():
        print(f"  {category:24} {hit}/{total}")
    print(f"wrote {RESULTS / 'results.csv'}")
    if args.min_hit3 is not None and hit3 < args.min_hit3:
        sys.exit(f"hit@{K} {hit3:.1%} is below the required {args.min_hit3:.0%}")


if __name__ == "__main__":
    main()
