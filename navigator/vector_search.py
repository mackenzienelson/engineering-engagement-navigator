"""Build and query the local vector index (MiniLM embeddings in Chroma).

Build:  python -m navigator.vector_search index [data/chunks.json]
Search: python -m navigator.vector_search search "How can my company sponsor a capstone?"

The first run downloads the all-MiniLM-L6-v2 ONNX model (no API key needed).

MiniLM reads at most 256 tokens, so chunks are split further at token
boundaries (with overlap) until every passage fits. Each rebuild goes into a
brand-new collection, and `active_index.json` is only switched to it after
every passage is written. A failed rebuild therefore leaves the previous index
in service, and older collections stay on disk for recovery.

Results are evidence candidates, not verified answers.
"""
import argparse
import functools
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from navigator import config

MODEL = "all-MiniLM-L6-v2"
MAX_TOKENS = 256        # MiniLM's input limit
SPLIT_TOKENS = 220      # target passage length, leaving room for special tokens
SPLIT_OVERLAP = 30
BATCH_SIZE = 32
MANIFEST = "active_index.json"


# ── Embedding model ─────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=1)
def embedding_tools():
    """(embedding_function, tokenizer), loaded once per process.

    Loading takes a few seconds and a lot of memory, so caching it matters for
    the server: without it, every request reloaded the model.
    """
    import onnxruntime
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    from tokenizers import Tokenizer

    onnxruntime.disable_telemetry_events()
    embed = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    print("Loading local MiniLM model (downloads automatically on first use)...", file=sys.stderr)
    embed(["Initialize the embedding model."])
    # A separate tokenizer for counting: the embedding tokenizer truncates and
    # pads, which would hide inputs that are too long.
    tokenizer = Tokenizer.from_str(embed.tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return embed, tokenizer


def token_count(tokenizer, text):
    return len(tokenizer.encode(text).ids)


def check_question(question, tokenizer):
    question = question.strip()
    if not question:
        raise ValueError("Enter a nonempty question.")
    if token_count(tokenizer, question) > MAX_TOKENS:
        raise ValueError("Question is too long for the embedding model. Please shorten it.")
    return question


def split_for_model(text, tokenizer, limit=SPLIT_TOKENS, overlap=SPLIT_OVERLAP):
    """Yield (char_start, char_end, passage) windows that each fit the model.

    Cuts at tokenizer offsets so no non-whitespace character is lost.
    """
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    if not offsets:
        raise ValueError("Text has no embeddable tokens.")

    start = 0
    while start < len(offsets):
        end = min(start + limit, len(offsets))
        left = 0 if start == 0 else offsets[start][0]
        right = len(text) if end == len(offsets) else offsets[end][0]
        part = text[left:right].strip()
        # A slice that starts mid-word can tokenize longer; shrink until it fits.
        while token_count(tokenizer, part) > MAX_TOKENS and end > start + 1:
            end -= 1
            right = offsets[end][0]
            part = text[left:right].strip()
        if not part or token_count(tokenizer, part) > MAX_TOKENS:
            raise ValueError("Could not split text within the model token limit.")
        yield left, right, part
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)


# ── Chunks in ───────────────────────────────────────────────────────────────

def load_chunks(path):
    chunks = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Expected a nonempty list of chunks.")
    seen = set()
    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk {i} must be an object.")
        for field in ("chunk_id", "document_id", "text", "url", "title"):
            if not isinstance(chunk.get(field), str) or not chunk[field].strip():
                raise ValueError(f"Chunk {i} needs a nonempty {field}.")
        if chunk["chunk_id"] in seen:
            raise ValueError("Duplicate chunk IDs found. Regenerate the chunks.")
        seen.add(chunk["chunk_id"])
        sources = chunk.get("sources")
        if not isinstance(sources, list) or not sources or not all(
                isinstance(s, dict) and all(isinstance(s.get(k), str) and s[k].strip() for k in ("url", "title"))
                for s in sources):
            raise ValueError(f"Chunk {i} needs sources, each with a URL and title.")
    return chunks


def passages_for(chunks, tokenizer):
    """Every model-sized passage as (passage_id, text, metadata)."""
    records = []
    for chunk in chunks:
        for left, right, text in split_for_model(chunk["text"], tokenizer):
            passage_id = hashlib.sha256(f"{chunk['chunk_id']}:{MODEL}:{left}:{right}".encode()).hexdigest()
            metadata = {
                "parent_chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "url": chunk["url"],
                "title": chunk["title"],
                "sources_json": json.dumps(chunk["sources"], ensure_ascii=False),
                "character_start": left,
                "character_end": right,
                "embedding_model": MODEL,
            }
            if chunk.get("content_hash"):
                metadata["content_hash"] = chunk["content_hash"]
            records.append((passage_id, text, metadata))
    return records


# ── Chroma ──────────────────────────────────────────────────────────────────

def _client(db):
    import chromadb
    return chromadb.PersistentClient(path=str(Path(db).resolve()),
                                     settings=chromadb.Settings(anonymized_telemetry=False))


def open_active_collection(db=config.DB):
    """The collection named by the active manifest, after checking it matches this model."""
    manifest_path = Path(db) / MANIFEST
    if not manifest_path.exists():
        raise ValueError("No index yet. Build it first: python -m navigator.vector_search index")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("embedding_model") != MODEL:
        raise ValueError(f"The index was built with a different model than {MODEL}. Rebuild it.")
    collection = _client(db).get_collection(manifest["collection"], embedding_function=None)
    if not collection.count():
        raise ValueError("The active index is empty. Rebuild it.")
    return collection


def build_index(chunks_path=config.CHUNKS, db=config.DB):
    chunks = load_chunks(chunks_path)
    embed, tokenizer = embedding_tools()
    records = passages_for(chunks, tokenizer)

    db = Path(db)
    db.mkdir(parents=True, exist_ok=True)
    client = _client(db)
    name = "psu_" + uuid.uuid4().hex
    collection = client.create_collection(name=name, embedding_function=None,
                                          configuration={"hnsw": {"space": "cosine"}},
                                          metadata={"embedding_model": MODEL})
    try:
        for start in range(0, len(records), BATCH_SIZE):
            batch = records[start:start + BATCH_SIZE]
            collection.add(ids=[r[0] for r in batch],
                           documents=[r[1] for r in batch],
                           metadatas=[r[2] for r in batch],
                           embeddings=embed([r[1] for r in batch]))
            print(f"Indexed {start + len(batch)}/{len(records)} passages", flush=True)
        if collection.count() != len(records):
            raise RuntimeError("Database count did not match the input.")

        manifest = {
            "collection": name,
            "embedding_model": MODEL,
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "input_sha256": hashlib.sha256(Path(chunks_path).read_bytes()).hexdigest(),
            "parent_chunks": len(chunks),
            "indexed_passages": len(records),
            "note": "Index time is not scrape time. Source freshness is tracked in data/freshness.json.",
        }
        # Write-then-rename, so readers never see a half-written manifest.
        temporary = db / f"active-{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, db / MANIFEST)
    except Exception:
        client.delete_collection(name)
        raise
    print(f"Built {db}: {len(chunks)} chunks -> {len(records)} passages. Previous collections kept for recovery.")


def semantic_search(question, db=config.DB, top_k=5):
    embed, tokenizer = embedding_tools()
    question = check_question(question, tokenizer)
    collection = open_active_collection(db)
    result = collection.query(query_embeddings=embed([question]), n_results=min(top_k, collection.count()),
                              include=["documents", "metadatas", "distances"])
    return [{"passage_id": pid, "text": text, "title": meta["title"],
             "sources": json.loads(meta["sources_json"]), "cosine_similarity": 1 - distance}
            for pid, text, meta, distance in zip(result["ids"][0], result["documents"][0],
                                                 result["metadatas"][0], result["distances"][0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index", help="Embed the chunks and build the database")
    build.add_argument("input", type=Path, nargs="?", default=config.CHUNKS)
    build.add_argument("--db", type=Path, default=config.DB)
    query = commands.add_parser("search", help="Find the closest passages by meaning only")
    query.add_argument("question")
    query.add_argument("--db", type=Path, default=config.DB)
    query.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.command == "search" and args.top_k < 1:
        parser.error("--top-k must be positive.")

    try:
        if args.command == "index":
            build_index(args.input, args.db)
            return
        for i, r in enumerate(semantic_search(args.question, args.db, args.top_k), 1):
            print(f"\nRESULT {i}: {r['title']}")
            print(f"Cosine similarity: {r['cosine_similarity']:.3f} (a ranking signal, not a confidence)")
            for source in r["sources"]:
                print(f"Source: {source['url']}")
            print(r["text"])
        print("\nNearest matches only; they don't prove the question is answerable.")
    except ImportError as error:
        parser.exit(1, f"Missing dependency: {error}\nRun: python -m pip install -r requirements.txt\n")
    except Exception as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
