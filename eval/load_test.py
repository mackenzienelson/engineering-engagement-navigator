"""Latency under concurrent users (requirement: 95% of responses within 5 s at 10 users).

Sends the in-scope queries from queries.jsonl to a running server from N
concurrent threads and reports p50 / p95 / max seconds and the error count.

Run:  python -m navigator.server                       (in one terminal)
      python eval/load_test.py --users 10 --rounds 2   (in another)

Measures this machine plus whichever model endpoint the server uses; re-run on
the deployment hardware for the number that matters.
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from _common import load_queries, percentile

TARGET_P95 = 5.0


def ask(url, question):
    """(seconds, error message or None)"""
    started = time.perf_counter()
    try:
        request = urllib.request.Request(url, data=json.dumps({"question": question}).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            json.load(response)
        return time.perf_counter() - started, None
    except urllib.error.HTTPError as error:
        return time.perf_counter() - started, f"HTTP {error.code}: {error.read()[:120].decode(errors='replace')}"
    except Exception as error:
        return time.perf_counter() - started, str(error)[:80]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8008/ask")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=1, help="how many questions each user asks")
    args = parser.parse_args()

    questions = [q["query"] for q in load_queries() if q["expected_urls"]]
    jobs = [questions[(user * args.rounds + r) % len(questions)]
            for user in range(args.users) for r in range(args.rounds)]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.users) as pool:
        results = list(pool.map(lambda q: ask(args.url, q), jobs))
    wall = time.perf_counter() - started

    seconds = [s for s, _ in results]
    errors = [e for _, e in results if e]
    p95 = percentile(seconds, 95)
    print(f"{len(jobs)} requests, {args.users} concurrent   p50 {percentile(seconds, 50):.1f}s   "
          f"p95 {p95:.1f}s   max {max(seconds):.1f}s   errors {len(errors)}   wall {wall:.1f}s")
    passed = p95 <= TARGET_P95 and not errors
    print(f"requirement: p95 <= {TARGET_P95:.0f} s at 10 users -> {'PASS' if passed else 'FAIL'}")
    for error in errors[:3]:
        print("  error:", error)


if __name__ == "__main__":
    main()
