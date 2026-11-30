# Penn State Engineering Engagement Navigator

A retrieval-augmented (RAG) chat assistant that helps companies, recruiters, research partners, and donors find the right official Penn State College of Engineering resource. Every sentence in an answer carries a citation to an official page, and sentences without a valid citation are removed in code before the user sees them. When the pages don't support an answer, the assistant says so and points to the closest official page instead of guessing.

| Measured on 40 labeled questions | Result | Target |
|---|---|---|
| Right page in the top 3 results | **94.3%** | ≥ 85% |
| Answer sentences supported by their cited source | **97.9%** | ≥ 95% |
| Off-topic questions refused | **5 / 5** | 100% |

Full results, methodology, and caveats are in [`eval/README.md`](eval/README.md).

## How it works

```mermaid
flowchart LR
    A[Penn State pages] -->|scraper| B[raw_pages.json]
    B -->|clean| C[clean_pages.json]
    C -->|chunk| D[chunks.json]
    D -->|vector_search index| E[(Chroma + MiniLM)]
    Q[Question] --> H{hybrid_search}
    E --> H
    H -->|top 5 passages| L[LLM]
    L -->|citation filter| R[Cited answer or refusal]
```

1. **Collect and clean.** A breadth-first crawler collects 96 pages from six seed sites. A rule-based cleaner strips the repeated site navigation and footers, cutting the corpus from 74,524 to 48,042 words, and records an audit for every page. Unrecognized layouts are flagged instead of trimmed by guesswork.
2. **Chunk.** Pages are deduplicated by content hash (94 unique) and split into 324 overlapping ~200-word chunks with content-addressed IDs, so the pipeline is reproducible down to the byte.
3. **Index.** Chunks are re-split at token boundaries to fit MiniLM's 256-token limit, embedded locally (no API key), and written to a new Chroma collection. The active index is swapped only after every passage is written, so a failed rebuild never takes down the live index.
4. **Retrieve.** Hybrid search runs keyword (BM25-style, with title boosting) and semantic (MiniLM cosine) rankings, then merges them with **reciprocal rank fusion**. Keywords catch exact names like "Learning Factory"; embeddings catch paraphrases. Results are limited to one passage per page so the top 5 cover different sources.
5. **Answer.** The model sees only the five numbered passages and must cite one after every sentence. Code, not the model, enforces the rules: sentences without a valid `[n]` are dropped, and if nothing survives the answer becomes a refusal with a handoff to the closest page.
6. **Serve.** A standard-library HTTP server exposes the answer API, a full-page web app, and an embeddable chat widget. Only whitelisted static files are served, request bodies are size-limited, and errors never leak stack traces.

## Features

- **Grounding enforced in code:** uncited or out-of-range citations are removed before display, so the model can't slip an unsupported sentence past the filter.
- **Hybrid retrieval with RRF:** combines two rankings without calibrating their incomparable score scales against each other.
- **Model-agnostic:** any OpenAI-compatible endpoint works, from NVIDIA's hosted API to local Ollama or vLLM, configured through `.env` with no code changes.
- **Built for concurrency:** the embedding model and corpus load once per process, retrieval is serialized behind a lock (~0.3 s), and model calls are capped by a semaphore so extra users queue instead of hitting rate-limit errors.
- **Evaluation harness:** hit@3 / MRR retrieval scoring, LLM-judged claim support, refusal rate, and a concurrent load test. CI fails if retrieval drops below 85%.
- **Freshness monitoring:** a monthly job re-fetches every indexed page and flags changed, removed, or redirected pages, with a one-command rebuild.
- **Accessible, injection-safe UI:** model output is rendered with `textContent` only (never `innerHTML`). The widget has ARIA roles, keyboard support, and reduced-motion handling.

## Quick start

Requires Python 3.9+. The first index build downloads the MiniLM model (~80 MB).

```bash
git clone https://github.com/mackenzienelson/engineering-engagement-navigator.git
cd engineering-engagement-navigator
bash scripts/setup.sh                 # Windows: .\scripts\setup.ps1
.venv/bin/python -m navigator.server  # open http://localhost:8008
```

The setup script creates a virtual environment, installs dependencies, builds the vector index, and configures a model: a local Ollama model sized to your hardware if Ollama is installed, otherwise a free hosted key from [build.nvidia.com](https://build.nvidia.com) placed in `.env` (see [`.env.example`](.env.example)).

### Other ways to run it

```bash
# Retrieval only, no LLM needed
python -m navigator.hybrid_search "How can my company sponsor a capstone project?"
python -m navigator.hybrid_search --json --top-k 3 "Who do I contact about a research partnership?"

# One answer from the command line
python -m navigator.answer "How do I post a job for engineering students?"

# Docker (dependencies, model, and index baked into the image)
docker build -t navigator .
docker run --rm navigator "How can my company sponsor a capstone project?"
docker run --rm -p 8008:8008 --env-file .env --entrypoint python navigator -m navigator.server --host 0.0.0.0
```

### Rebuilding the data

The committed data is ready to index. Rebuild it only after re-crawling:

```bash
pip install -r requirements-scraper.txt
python -m navigator.scraper && python -m navigator.clean && python -m navigator.chunk
python -m navigator.vector_search index
# or, only if pages actually changed:
python -m navigator.refresh --rebuild
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/ask` | `{"question": "..."}` | `answer`, `refused`, `citations`, `evidence`, `fallback`, `reply` (plain text), `seconds` |
| `POST` | `/api/chat` | `{"message": "..."}` | `reply`, `sources`, `passages` (the shape the widget uses) |
| `GET` | `/api/health` | | `{"status": "ok"}` |

## Project structure

```
navigator/            Python package (standard library + chromadb)
  scraper.py            crawl the seed sites
  clean.py              strip site boilerplate, with a per-page audit
  chunk.py              dedupe and split into overlapping, content-addressed chunks
  enrich.py             add category / unit / contact / date metadata
  vector_search.py      MiniLM embeddings + Chroma index with atomic swap
  hybrid_search.py      BM25-style keywords + embeddings, merged with reciprocal rank fusion
  llm.py                OpenAI-compatible client with retry and backoff
  answer.py             prompt, citation filter, refusal and handoff
  server.py             HTTP API and static files
  refresh.py            monthly freshness check and rebuild
  config.py             paths and .env loading
web/                  full-page app (index.html) and embeddable widget (widget.html, chatbot.js/.css)
data/                 raw → clean → chunked corpus, enrichment cache, freshness manifest
eval/                 labeled queries, evaluation scripts, committed results
tests/                offline unit tests (no network, model, or API key needed)
scripts/              one-step setup for macOS/Linux and Windows
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q      # 37 offline tests
```

The tests cover the citation filter, refusals and handoffs, keyword scoring, cleaning and chunking (including a check that the committed data regenerates byte-for-byte from the raw scrape), and the server's file whitelist and input limits. CI runs them on every push, then builds the index and gates on the retrieval evaluation.

## Limitations

- The scrape stores flattened text, so some heading boundaries and joined words can't be recovered downstream. HTML-aware extraction would fix that.
- Response time at 10 concurrent users is bounded by the model host; see [`eval/README.md`](eval/README.md#what-the-numbers-mean).
- The citation filter guarantees every sentence *has* a valid citation, not that the citation supports it. `eval/claims.py` measures support separately, and a manual audit is the ground truth.
- The index is rebuilt in full rather than updated incrementally, which is fine at this corpus size (577 passages).

## Team

Built by a Penn State College of Engineering student team, Fall 2026:

- Advait Prakash Biju
- Vanisha Gupta
- Mackenzie Nelson (front end and database integration)
- Advait Sadineni (labeled the evaluation set)
- Christian Schmitz
- Ali Shamji
- Ariana Sookoo
