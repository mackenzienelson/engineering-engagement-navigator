# Evaluation

Measured results for every requirement that has a number attached, plus the scripts to re-run them. Run everything from the repository root after building the index (`python -m navigator.vector_search index`).

## Results

| Requirement | Metric | Result | Target | Script |
|---|---|---|---|---|
| R4 retrieval relevance | hit@3 over 35 labeled in-scope queries | **94.3%** (33/35), MRR 0.800 | ≥ 85% | `run_eval.py` |
| R14 grounded claims | sentences a judge model rated supported by their cited passages | **97.9%** (137/140) | ≥ 95% | `claims.py` |
| Unsupported questions | refusal rate on 5 out-of-scope queries | **100%** (5/5); 1 in-scope query also refused (#15) | 100% | `claims.py` |
| R11 resource metadata | records with title, category, unit, URL, retrieval date | **30/30**; a contact found on 10/30 (never guessed) | 30/30 | `python -m navigator.enrich --check` |
| Response time, hosted model | p50 / p95 seconds | one at a time **5.3 / 35.2**; 10 concurrent users **23.0 / 29.0**, 0 errors | p95 ≤ 5 s at 10 users | `run_answers.py`, `load_test.py` |
| Response time, local model | gemma3:12b via Ollama on a 16 GB RTX 5080 laptop | one at a time **4.1 / 5.8**; 10 concurrent users **22.9 / 32.9**, 0 errors | p95 ≤ 5 s at 10 users | same, with the `NAVIGATOR_LLM_*` variables set |
| R14 + refusals, local model | same procedure, judged by qwen2.5:7b-instruct | **91.9%** supported (124/135); out-of-scope refusal **80%** (4/5) | ≥ 95% / 100% | `results/answers_local.jsonl`, `results/claims_local.csv` |
| R9 corpus freshness | every indexed URL re-fetched and hashed | **96 checked, 0 removed, 2 redirected** | ≤ 1 month old | `python -m navigator.refresh`, monthly CI job |

All results were measured October 14–22, 2026.

## What the numbers mean

**Response time is the one open requirement, and it's a hardware question.** Retrieval takes about 0.3 s. Everything else is the language model. On a 16 GB laptop GPU, a 12B model answers a single question in about 4 s but serves one request at a time, so ten simultaneous users queue up (p95 32.9 s, zero errors). The free hosted endpoint ranged from 3 s to 37 s per request and rate-limits at about ten simultaneous long prompts. `navigator/answer.py` therefore caps in-flight model calls (`NAVIGATOR_LLM_CONCURRENCY`, default 4) so extra users wait rather than get errors. Reaching 5 s at 10 users needs a larger local model with request batching (for example vLLM on the sponsor's 128 GB DGX Spark), which uses the same code with a different `.env`.

**Grounding is lower locally** (91.9% vs. 97.9%) because the 12B model is weaker and the local judge is stricter. The two numbers aren't directly comparable, and the test plan's 30-answer manual audit remains the ground truth.

**Retrieval misses.** Labels were written by one teammate (Advait Sadineni) against the 96 scraped pages and kept strict. The two misses (#18, #26) returned pages a reader might call relevant. By category: recruiting 7/7, research 5/5, capstone 5/5, student orgs 4/5, events 4/5, giving 5/5, employee education 3/3. Employee education has only two pages in the corpus, which is a scraper coverage gap, not a ranking problem.

**The three unsupported sentences:** one was a sentence-splitting artifact ("Monday through Friday)." split from its sentence), one added an approval window the page doesn't state, and one named a calendar page that wasn't among the cited passages. The one in-scope refusal (#15, the capstone submission deadline) was a retrieval miss: the deadline sat in a chunk outside the top five.

**Known measurement issue, since fixed.** In the hosted run, answer #3 put its citations after the periods ("Text. [1]"). The old sentence splitter treated each citation as its own sentence and dropped the text, so the stored answer is just `[2][4] [4] [4] [2] [2]`, and `claims.py` skipped it as too short to score. The splitter now keeps a trailing citation with its sentence (see `tests/test_answer.py`). The table above reflects the original run; re-running `run_answers.py` and `claims.py` will include #3.

**Run-to-run variation.** Chroma's HNSW vector index is approximate, and near-tied passages can swap order between runs, even on the same index. Expect hit@3 and MRR to move slightly between runs.

## Files

| File | What it does |
|---|---|
| `queries.jsonl` | 40 questions: 35 in scope across the seven engagement categories, each with hand-labeled expected pages, and 5 out of scope that should be refused |
| `run_eval.py` | hit@3 and MRR through `navigator.hybrid_search.retrieve`. `--min-hit3 0.85` makes it a CI gate. Writes `results/results.csv` |
| `run_answers.py` | Answers every query and records the answer, cited passages, refusal flag, and seconds. Writes `results/answers.jsonl` |
| `claims.py` | Splits each answer into sentences and asks a judge model whether each is supported by only the passages it cited. Writes `results/claims.csv` |
| `load_test.py` | N concurrent users against a running server; reports p50/p95/max |
| `results/` | The committed outputs behind the table above, including the `_local` files from the local-model run |

## Re-running on new hardware

```bash
bash scripts/setup.sh gemma3:27b                 # or qwen3:32b, llama3.3:70b
OLLAMA_NUM_PARALLEL=8 ollama serve &             # lets Ollama batch requests
.venv/bin/python -m navigator.server --host 0.0.0.0 &
.venv/bin/python eval/load_test.py --users 10    # the latency requirement
.venv/bin/python eval/run_answers.py && .venv/bin/python eval/claims.py   # grounding + refusals
```

Try models in that order and stop at the first that passes p95 ≤ 5 s with R14 ≥ 95%. If none passes on latency, `OLLAMA_NUM_PARALLEL` is the knob to turn. If none passes on grounding, adjust the prompt rather than the model.
