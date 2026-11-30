"""Hybrid retrieval: combine keyword (BM25-style) and semantic (MiniLM) rankings.

Run: python -m navigator.hybrid_search "How can an employer post jobs for engineering students?"
     python -m navigator.hybrid_search --json --top-k 3 "..."

Keyword search catches exact names and terms ("Learning Factory", "IPAC") that
embeddings can blur; semantic search catches paraphrases that share no words.
The two rankings are merged with reciprocal rank fusion (RRF), which uses
only each passage's rank in each list, so the two incomparable score scales
never have to be calibrated against each other.

Returns at most one passage per document so the top results cover different
pages. These are evidence candidates, not answers.
"""
import argparse
import functools
import json
import math
import re
from collections import Counter
from pathlib import Path

from navigator import config
from navigator.vector_search import check_question, embedding_tools, open_active_collection

STOP_WORDS = set(
    "a an the how can could would should my our your their its it i we you they to of on in at for "
    "from by with and or is are be do does have has will what which please me us about".split())
TITLE_WEIGHT = 3       # title terms count three times: a topic match in the title is a strong signal
CANDIDATES = 100       # how deep each ranked list goes before fusion
RRF_K = 60             # standard RRF constant; damps the influence of any single top rank
BM25_K1, BM25_B = 1.5, 0.75


def terms(text):
    """Lowercase word tokens with stop words removed and light suffix stripping."""
    result = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        result.append(word)
    return result


class KeywordIndex:
    """BM25-style scoring over a fixed set of passages (term bags built once)."""

    def __init__(self, documents, metadatas):
        self.bags = [Counter(terms(meta["title"]) * TITLE_WEIGHT + terms(text))
                     for text, meta in zip(documents, metadatas)]
        self.lengths = [sum(bag.values()) for bag in self.bags]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1) or 1
        self.document_frequency = Counter(term for bag in self.bags for term in bag)

    def scores(self, question):
        n = len(self.bags)
        query_terms = set(terms(question))
        scores = []
        for bag, length in zip(self.bags, self.lengths):
            score = 0.0
            for term in query_terms:
                tf = bag[term]
                if not tf:
                    continue
                df = self.document_frequency[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                norm = 1 - BM25_B + BM25_B * length / self.average_length
                score += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * norm)
            scores.append(score)
        return scores


def keyword_scores(question, documents, metadatas):
    return KeywordIndex(documents, metadatas).scores(question)


@functools.lru_cache(maxsize=4)
def _load_corpus(db, collection_name):
    """All passages plus their keyword index, loaded once per index build."""
    collection = open_active_collection(db)
    corpus = collection.get(include=["documents", "metadatas"])
    return collection, corpus, KeywordIndex(corpus["documents"], corpus["metadatas"])


def _active_collection_name(db):
    manifest = Path(db) / "active_index.json"
    return json.loads(manifest.read_text(encoding="utf-8"))["collection"] if manifest.exists() else None


def retrieve(question, db=config.DB, top_k=5):
    """The `top_k` best passages, at most one per document, best first."""
    db = str(Path(db).resolve())
    if _active_collection_name(db) is None:
        raise ValueError("No index yet. Build it first: python -m navigator.vector_search index")
    embed, tokenizer = embedding_tools()
    question = check_question(question, tokenizer)
    # Keyed by collection name, so rebuilding the index picks up the new corpus.
    collection, corpus, keyword_index = _load_corpus(db, _active_collection_name(db))
    ids = corpus["ids"]

    lexical = keyword_index.scores(question)
    keyword_order = sorted((i for i in range(len(ids)) if lexical[i] > 0), key=lambda i: (-lexical[i], ids[i]))
    keyword_ranks = {ids[i]: rank for rank, i in enumerate(keyword_order[:CANDIDATES], 1)}

    vector = collection.query(query_embeddings=embed([question]),
                              n_results=min(CANDIDATES, len(ids)), include=["distances"])
    vector_ranks = {pid: rank for rank, pid in enumerate(vector["ids"][0], 1)}
    distances = dict(zip(vector["ids"][0], vector["distances"][0]))

    results = []
    for i, pid in enumerate(ids):
        vr, kr = vector_ranks.get(pid), keyword_ranks.get(pid)
        if vr is None and kr is None:
            continue
        meta = corpus["metadatas"][i]
        results.append({
            "passage_id": pid,
            "text": corpus["documents"][i],
            "title": meta["title"],
            "sources": json.loads(meta["sources_json"]),
            "fusion_score": (1 / (RRF_K + vr) if vr else 0) + (1 / (RRF_K + kr) if kr else 0),
            "keyword_rank": kr,
            "vector_rank": vr,
            "cosine_similarity": 1 - distances[pid] if pid in distances else None,
            "document_id": meta["document_id"],
        })
    results.sort(key=lambda r: (-r["fusion_score"], r["passage_id"]))

    selected, seen_documents = [], set()
    for result in results:
        if result["document_id"] not in seen_documents:
            seen_documents.add(result["document_id"])
            selected.append(result)
            if len(selected) == top_k:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question")
    parser.add_argument("--db", type=Path, default=config.DB)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="print structured results")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    try:
        results = retrieve(args.question, args.db, args.top_k)
    except Exception as error:
        parser.exit(1, f"Error: {error}\n")

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    for i, result in enumerate(results, 1):
        print(f"\nRESULT {i}: {result['title']}")
        print(f"Keyword rank: {result['keyword_rank']}; meaning rank: {result['vector_rank']}")
        for source in result["sources"]:
            print(f"Source: {source['url']}")
        print(result["text"])
    print("\nEvidence candidates only; they still need to support an answer.")


if __name__ == "__main__":
    main()
