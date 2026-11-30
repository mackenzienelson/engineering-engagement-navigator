"""Grounded answers: retrieve evidence, answer with a citation on every sentence,
and refuse when the evidence doesn't support an answer.

Run: python -m navigator.answer "How can my company sponsor a capstone project?"
     python -m navigator.answer --json "..."
     python -m navigator.answer --selfcheck

Guarantees, enforced in code rather than trusted to the model:
- Every sentence must end with a citation [n] pointing at one of the retrieved
  passages. Sentences without a valid citation are dropped before the answer is
  returned, so an uncited claim never reaches the user.
- If the model can't support an answer it replies NO_VERIFIED_ANSWER. The
  response then still names the closest official page, so a refusal is never
  a dead end.
- Retrieval always passes its top passages to the model; the model's refusal
  plus the citation filter decide what is answerable.

Limitation: this checks that each sentence *has* a valid citation, not that the
cited passage actually supports it. eval/claims.py measures that separately.
"""
import argparse
import json
import os
import re
import threading
from pathlib import Path

from navigator import config
from navigator.hybrid_search import retrieve
from navigator.llm import chat

REFUSAL = "NO_VERIFIED_ANSWER"
TOP_K = 5
CONTACT_PAGE = {"title": "Connect with Career Resources & Employer Relations",
                "url": "https://career.engr.psu.edu/connect.aspx"}
REFUSAL_MESSAGE = "I couldn't verify an answer to that from official Penn State Engineering pages."

SYSTEM_PROMPT = f"""You help external organizations (companies, recruiters, research partners, donors) find official Penn State College of Engineering resources.

Rules:
1. Use ONLY the numbered evidence passages below. Do not use outside knowledge.
2. Every sentence must end with a citation like [2] naming the passage that supports it. A sentence may cite more than one passage: [1][3].
3. Name specific pages, programs, offices, and contacts from the evidence when they exist.
4. If the evidence does not directly answer the question asked, reply with exactly {REFUSAL} and nothing else. Never answer a different question than the one asked, and never write a sentence saying the evidence lacks something.
5. Answer in at most 5 sentences. No preamble.
6. Your first line must be exactly ANSWERABLE or {REFUSAL}, on its own line, before anything else. If the question is outside the evidence, there is nothing else."""

# Sentence boundary: end punctuation or a closing citation bracket, then whitespace,
# except after the abbreviations this corpus uses ("Dr. Parkinson", "Ph.D. students"),
# and never right before a citation, so "Text. [1]" keeps [1] with its sentence.
# eval/claims.py imports this so scoring splits sentences exactly the same way.
SENTENCE_SPLIT = re.compile(
    r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bProf\.)(?<!\bSt\.)(?<!\bvs\.)(?<!\bNo\.)"
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bPh\.D\.)(?<!\bU\.S\.)(?<=[.!?\]])\s+(?!\[\d+\])")
CITATION = re.compile(r"\[(\d+)\]")
# "Text. [1][2]" -> "Text [1][2]." so every kept sentence reads the same way.
TRAILING_CITATIONS = re.compile(r"([.!?])\s*((?:\[\d+\])+)$")

# Retrieval is serialized: the first concurrent requests used to each load the
# embedding model and crash. Once warm it takes ~0.3 s, and the model call runs
# outside the lock.
_retrieval_lock = threading.Lock()
# The free hosted endpoint returns 429 at ~10 simultaneous long prompts, so cap
# in-flight model calls; extra users wait instead of getting an error.
_llm_slots = threading.Semaphore(int(os.environ.get("NAVIGATOR_LLM_CONCURRENCY", "4")))


def warm_up(db=config.DB):
    """Load the embedding model and corpus once, before serving traffic."""
    with _retrieval_lock:
        retrieve("warm up", db, 1)


def build_prompt(question, evidence):
    blocks = [f"[{i}] {e['title']}\nURL: {e['sources'][0]['url']}\n{e['text']}"
              for i, e in enumerate(evidence, 1)]
    return "Evidence:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def keep_cited(text, n):
    """Keep only sentences whose citations are all in 1..n (and that have at least one)."""
    kept = []
    for sentence in SENTENCE_SPLIT.split(text.strip()):
        cites = [int(c) for c in CITATION.findall(sentence)]
        if cites and all(1 <= c <= n for c in cites):
            kept.append(TRAILING_CITATIONS.sub(r" \2\1", sentence.strip()))
    return " ".join(kept)


def fallback_page(evidence):
    """Where to send someone after a refusal.

    The top passage's page, but only when keyword and semantic search both rank
    it in their top 3. A keyword-only match once sent "football tickets" to the
    internships page, so a weak match falls back to the general contact page.
    """
    if evidence and all((evidence[0].get(k) or 99) <= 3 for k in ("keyword_rank", "vector_rank")):
        return {"title": evidence[0]["title"], "url": evidence[0]["sources"][0]["url"]}
    return dict(CONTACT_PAGE)


def answer(question, db=config.DB, top_k=TOP_K, llm=chat, retriever=retrieve):
    with _retrieval_lock:
        evidence = retriever(question, db, top_k)
    with _llm_slots:
        reply = llm([{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": build_prompt(question, evidence)}])

    reply = re.sub(r"^\s*ANSWERABLE\s*", "", reply)  # the decision line (prompt rule 6)
    cited_text = "" if REFUSAL in reply[:40] else keep_cited(reply, len(evidence))
    used = sorted({int(c) for c in CITATION.findall(cited_text)})

    out = {
        "question": question,
        "answer": cited_text,
        "refused": not cited_text,
        "citations": [{"n": i, "title": evidence[i - 1]["title"], "url": evidence[i - 1]["sources"][0]["url"]}
                      for i in used],
        "evidence": [{"n": i, "title": e["title"], "url": e["sources"][0]["url"], "text": e["text"]}
                     for i, e in enumerate(evidence, 1)],
    }
    if out["refused"]:
        out["fallback"] = fallback_page(evidence)
    return out


def render(out):
    """Plain text for the chat widget (which renders textContent, never HTML)."""
    if out["refused"]:
        message = REFUSAL_MESSAGE
        if out.get("fallback"):
            message += f"\nThe closest official page is: {out['fallback']['title']}\n{out['fallback']['url']}"
        return message
    lines = [out["answer"], "", "Sources:"]
    lines += [f"[{c['n']}] {c['title']}\n{c['url']}" for c in out["citations"]]
    return "\n".join(lines)


def _selfcheck():
    assert keep_cited("Post jobs on Nittany Lion Careers [1]. I think so. Fees apply [2][1].", 2) == \
        "Post jobs on Nittany Lion Careers [1]. Fees apply [2][1]."
    assert keep_cited("Made up fact [7].", 2) == ""
    evidence = [{"title": "T", "sources": [{"url": "https://x.psu.edu/a"}], "text": "t",
                 "keyword_rank": 1, "vector_rank": 2}]
    fake_retriever = lambda q, db, k: evidence
    out = answer("q", llm=lambda m: "ANSWERABLE\nYes [1].", retriever=fake_retriever)
    assert out["answer"] == "Yes [1]." and out["citations"][0]["url"] == "https://x.psu.edu/a" and not out["refused"]
    out = answer("q", llm=lambda m: REFUSAL, retriever=fake_retriever)
    assert out["refused"] and out["fallback"]["url"] == "https://x.psu.edu/a"
    weak = [{**evidence[0], "vector_rank": 20}]
    out = answer("q", llm=lambda m: REFUSAL, retriever=lambda q, db, k: weak)
    assert out["fallback"]["url"].endswith("/connect.aspx")
    print("selfcheck ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--db", type=Path, default=config.DB)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        return _selfcheck()
    if not args.question:
        parser.error("a question is required")
    out = answer(args.question, args.db)
    print(json.dumps(out, ensure_ascii=False, indent=2) if args.json else render(out))


if __name__ == "__main__":
    main()
