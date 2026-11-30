"""Split cleaned pages into overlapping, content-addressed chunks for indexing.

Run: python -m navigator.chunk [input] [--output data/chunks.json] [--chunk-size 200] [--overlap 40]

- Pages with identical text (after whitespace normalization) become one document
  that lists every URL it appeared at, so duplicates are indexed once.
- Each document is cut into `chunk_size`-word windows that overlap by `overlap`
  words, so a fact near a boundary is fully contained in at least one chunk.
- IDs are SHA-256 hashes of the content and its sources, so re-running on the
  same input reproduces the same IDs, and any change to a page changes its IDs.

The output holds text and provenance only. Embeddings are computed by
navigator.vector_search.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from navigator import config
from navigator.clean import require_page_fields


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def group_duplicates(pages):
    """{content_hash: {"text", "sources": [{url, title}]}} with exact-text duplicates merged."""
    if not isinstance(pages, list):
        raise ValueError("Input must be a JSON list of page objects.")
    groups = {}
    for number, page in enumerate(pages, 1):
        require_page_fields(page, f"Page {number}")
        url = page["url"].strip()
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Page {number} has an invalid HTTP(S) URL.")
        content = re.sub(r"\s+", " ", page["content"]).strip()
        group = groups.setdefault(digest(content), {"text": content, "sources": []})
        source = {"url": url, "title": page["title"].strip()}
        if source not in group["sources"]:
            group["sources"].append(source)
    return groups


def prepare(pages, size=200, overlap=40):
    """Returns (chunks, number_of_unique_documents)."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require chunk size > 0 and 0 <= overlap < size.")
    groups = group_duplicates(pages)

    chunks = []
    for content_hash, group in groups.items():
        sources = sorted(group["sources"], key=lambda s: (s["url"], s["title"]))
        # Including the URLs means a change in provenance also changes the document ID.
        document_id = digest(content_hash + "\n" + "\n".join(s["url"] for s in sources))
        words = group["text"].split()

        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunks.append({
                "chunk_id": digest(f"{document_id}:{size}:{overlap}:{start}:{end}"),
                "document_id": document_id,
                "content_hash": content_hash,
                "text": " ".join(words[start:end]),
                "url": sources[0]["url"],
                "title": sources[0]["title"],
                "sources": sources,
                "word_start": start,
                "word_end": end,
                "word_count": end - start,
                "scraped_at": None,  # the scraper records no crawl time; don't invent one
            })
            if end == len(words):
                break
            start = end - overlap
    return chunks, len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, nargs="?", default=config.CLEAN_PAGES)
    parser.add_argument("--output", type=Path, default=config.CHUNKS)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=40)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Output must differ from input; keep the original pages.")

    try:
        pages = json.loads(args.input.read_text(encoding="utf-8"))
        chunks, unique = prepare(pages, args.chunk_size, args.overlap)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(chunks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Input pages: {len(pages)}; unique documents: {unique}; chunks: {len(chunks)}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
