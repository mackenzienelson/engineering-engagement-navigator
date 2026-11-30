"""Claim-level grounding (requirement R14: >= 95% of factual claims supported by
the retrieved sources), plus the refusal rate on out-of-scope questions.

Reads eval/results/answers.jsonl (from run_answers.py). Each answer is split into
sentences, and a judge model sees the sentences and ONLY the passages that answer
cited, labeling each sentence SUPPORTED or UNSUPPORTED. Writes eval/results/claims.csv.

Run from the repo root:
    python eval/claims.py [--answers eval/results/answers_local.jsonl --output eval/results/claims_local.csv]
    python eval/claims.py --selfcheck

Set NAVIGATOR_JUDGE_MODEL to judge with a different model family than the one
that wrote the answers. The judge is still a second model checking the first,
so the test plan's 30-answer manual audit remains the ground truth. A sentence
is treated as one claim, so a sentence with two facts is scored as one.
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path

from _common import RESULTS
from navigator.answer import CITATION, REFUSAL, SENTENCE_SPLIT

TARGET = 0.95
MIN_CLAIM_WORDS = 3
JUDGE_PROMPT = """You are checking whether each numbered sentence is directly supported by the evidence passages. A sentence is SUPPORTED only if every fact in it (names, numbers, steps, contacts, conditions) appears in the evidence. Ignore the citation markers like [1].

Evidence:
{evidence}

Sentences:
{sentences}

Reply with one line per sentence in the form `<number>: SUPPORTED` or `<number>: UNSUPPORTED`, nothing else."""


def split_claims(answer):
    """Sentences (split exactly as navigator.answer splits them) with citations removed."""
    sentences = SENTENCE_SPLIT.split(answer.strip())
    return [re.sub(r"\s*" + CITATION.pattern, "", s).strip() for s in sentences if len(s.split()) >= MIN_CLAIM_WORDS]


def llm_judge(claims, evidence):
    from navigator import llm
    if os.environ.get("NAVIGATOR_JUDGE_MODEL"):
        llm.use_model(os.environ["NAVIGATOR_JUDGE_MODEL"])  # process-wide; this script only judges
    prompt = JUDGE_PROMPT.format(
        evidence="\n\n".join(f"[{i}] {e}" for i, e in enumerate(evidence, 1)),
        sentences="\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)))
    reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=2000)
    verdicts = {int(n): v.upper().startswith("SUPPORTED") for n, v in re.findall(r"(\d+)\s*[:.)]\s*(\w+)", reply)}
    return [verdicts.get(i, False) for i in range(1, len(claims) + 1)]


def score(rows, judge=llm_judge):
    """Returns (per-claim rows, supported fraction, out-of-scope refusal rate or None, claims scored)."""
    out, supported, total, refusals, out_of_scope = [], 0, 0, 0, 0
    for row in rows:
        refused = row["answer"].strip() == REFUSAL
        if row.get("out_of_scope"):
            out_of_scope += 1
            refusals += refused
            continue
        if refused:
            out.append({"id": row["id"], "claim": REFUSAL, "supported": ""})
            continue
        claims = split_claims(row["answer"])
        if not claims:
            continue
        # The answering model saw each passage with its title and URL, so the judge
        # must too; otherwise "see the Continuing Education page at <url>" is unsupported.
        titles = row.get("cited_titles") or [""] * len(row["cited"])
        urls = row.get("cited_urls") or [""] * len(row["cited"])
        evidence = [f"{t}\nURL: {u}\n{text}".strip() for t, u, text in zip(titles, urls, row["cited"])]
        for claim, ok in zip(claims, judge(claims, evidence)):
            total += 1
            supported += ok
            out.append({"id": row["id"], "claim": claim, "supported": int(ok)})
    return (out, supported / total if total else 0.0,
            refusals / out_of_scope if out_of_scope else None, total)


def _selfcheck():
    fake_judge = lambda claims, ev: [c.rstrip(".").lower() in " ".join(ev).lower() for c in claims]
    rows = [{"id": 1, "answer": "Sponsors donate four thousand dollars [1]. The moon is cheese [1].",
             "cited": ["To support project expenses, sponsors donate four thousand dollars to the College."],
             "out_of_scope": False},
            {"id": 2, "answer": REFUSAL, "cited": [], "out_of_scope": True},
            {"id": 3, "answer": "Tuition is free.", "cited": [], "out_of_scope": True}]
    out, pct, refusal_rate, total = score(rows, fake_judge)
    assert split_claims(rows[0]["answer"]) == ["Sponsors donate four thousand dollars.", "The moon is cheese."]
    assert total == 2 and abs(pct - 0.5) < 1e-9 and refusal_rate == 0.5 and len(out) == 2, (pct, refusal_rate, out)
    print("selfcheck ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", type=Path, default=RESULTS / "answers.jsonl")
    parser.add_argument("--output", type=Path, default=RESULTS / "claims.csv")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        return _selfcheck()

    rows = [json.loads(line) for line in args.answers.read_text(encoding="utf8").splitlines() if line.strip()]
    out, pct, refusal_rate, total = score(rows)
    with args.output.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "claim", "supported"])
        writer.writeheader()
        writer.writerows(out)

    in_scope_refused = sum(1 for r in rows if not r.get("out_of_scope") and r["answer"].strip() == REFUSAL)
    print(f"claims scored: {total}   supported: {pct:.1%}   target: {TARGET:.0%}   {'PASS' if pct >= TARGET else 'FAIL'}")
    print(f"out-of-scope refusal rate: {'n/a' if refusal_rate is None else f'{refusal_rate:.0%}'}   "
          f"in-scope refusals (should be 0): {in_scope_refused}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
