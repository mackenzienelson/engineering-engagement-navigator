"""Generate a grounded answer for every query in queries.jsonl and record latency.

Writes eval/results/answers.jsonl (the input for claims.py) and prints p50/p95
seconds per answer.

Run from the repo root with the index built and an LLM configured (.env):
    python eval/run_answers.py [--output eval/results/answers_local.jsonl]

Latency here is one request at a time; load_test.py measures concurrent users.
"""
import argparse
import json
import time
from pathlib import Path

from _common import RESULTS, ROOT, load_queries, percentile
from navigator.answer import REFUSAL


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=RESULTS / "answers.jsonl")
    args = parser.parse_args()
    from navigator.answer import answer

    rows, seconds = [], []
    for query in load_queries():
        started = time.perf_counter()
        out = answer(query["query"], ROOT / "vector_db")
        elapsed = time.perf_counter() - started
        seconds.append(elapsed)
        cited = {c["n"] for c in out["citations"]}
        rows.append({
            "id": query["id"], "category": query["category"], "query": query["query"],
            "answer": REFUSAL if out["refused"] else out["answer"],
            "cited": [e["text"] for e in out["evidence"] if e["n"] in cited],
            "cited_urls": [c["url"] for c in out["citations"]],
            "cited_titles": [c["title"] for c in out["citations"]],
            "out_of_scope": query["category"] == "out-of-scope",
            "refused": out["refused"],
            "seconds": round(elapsed, 2),
        })
        status = "REFUSED" if out["refused"] else "answered"
        print(f"{query['id']:>3} {elapsed:5.1f}s {status:8} {query['query'][:60]}", flush=True)

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    print(f"\n{len(rows)} answers   p50 {percentile(seconds, 50):.1f}s   "
          f"p95 {percentile(seconds, 95):.1f}s   wrote {args.output}")


if __name__ == "__main__":
    main()
