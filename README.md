# Orbitra Assist — RAG-based Customer Support Assistant

> Practical task: *Development of RAG-based AI system* (EPAM Gen AI course, module 03).
>
> **Module 04 (Advanced RAG):** metrics, automated evaluation and three enhancement iterations are
> described in [REPORT.md](REPORT.md); see also [section 9](#9-advanced-rag-evaluation-and-enhancements-module-04).


## 1. Main idea

**Orbitra Assist** is an AI support assistant for the (fictional) smart-home appliance brand
**Orbitra Home**. A customer asks a question in natural language — *"My vacuum shows E06, what
should I do?"*, *"How often do I descale the coffee machine?"*, *"Is a broken battery covered by
warranty after 18 months?"* — and the assistant answers **strictly based on the official product
documentation**, citing the documents it used.

Why this idea is a good fit for RAG:

* **The knowledge is private and non-public.** Orbitra Home is invented, so no LLM has its manuals,
  error codes or policies in its training data. Without retrieval the model can only hallucinate;
  with retrieval it answers correctly. This makes the value of RAG directly measurable.
* **Answers must be precise.** Error codes, intervals ("replace every 3 months"), limits
  ("2.4 GHz Wi-Fi only", "max 20 mm thresholds") and policy terms are exact facts — a typical
  real-world support scenario where hallucinations are expensive.
* **The data is heterogeneous.** Long-form manuals, tabular error codes, Q&A pairs, legal-style
  policies and versioned release notes require different chunking strategies and metadata, which
  makes the retrieval part non-trivial.

## 2. Key concepts

| Concept | How it is used in the project |
|---|---|
| **RAG (Retrieval-Augmented Generation)** | The user question is embedded, the most similar knowledge chunks are retrieved from a vector DB and placed into the LLM context together with the question. |
| **Embeddings** | Every chunk of the dataset and every user query is converted into a dense vector by the same embedding model, so semantic similarity = vector proximity. |
| **Vector search** | Cosine similarity / ANN (HNSW index) search over chunk vectors, top-*k* results. |
| **Metadata filtering** | Each chunk carries a payload (`product_id`, `doc_type`, `section`, ...). Search can be narrowed to one product (e.g. only *BrewMate C3* docs). |
| **Grounded generation** | The system prompt instructs the LLM to answer only from the provided context, cite sources, and say "I don't know" when the context has no answer. |
| **Evaluation set** | A hand-written set of questions with expected answers and expected source documents, used to check retrieval quality (hit@k) and answer correctness. |

## 3. Dataset concept

The dataset is a **synthetic but realistic product knowledge base** for four Orbitra Home products,
created with LLM assistance and then manually reviewed for internal consistency (the same facts —
intervals, codes, limits — match across manuals, FAQ, error tables and the evaluation set).

| Product ID | Product | Category |
|---|---|---|
| `robovac-r7` | Orbitra RoboVac R7 | Robot vacuum & mop |
| `brewmate-c3` | Orbitra BrewMate C3 | Bean-to-cup coffee machine |
| `airpure-a5` | Orbitra AirPure A5 | Air purifier |
| `thermosmart-t2` | Orbitra ThermoSmart T2 | Smart thermostat |

### Document types

| `doc_type` | Files | Format | Chunking unit |
|---|---|---|---|
| `manual` | `data/raw/manuals/*.md` | Markdown + YAML front matter | Section (`##` / `###` heading) |
| `troubleshooting` | `data/raw/troubleshooting/error_codes.csv` | CSV, one row per error code | One row = one chunk |
| `faq` | `data/raw/faq/faq.jsonl` | JSON Lines, one Q&A per line | One Q&A pair = one chunk |
| `policy` | `data/raw/policies/*.md` | Markdown + YAML front matter | Section |
| `release_notes` | `data/raw/release_notes/firmware.md` | Markdown + YAML front matter | One firmware version = one chunk |

Supporting files:

* `data/raw/catalog.json` — the dataset manifest: products and the list of all source documents
  with their metadata.
* `data/eval/eval_questions.jsonl` — evaluation questions with expected answers and the IDs of the
  documents that contain the answer (includes "out-of-scope" questions to test refusal behaviour).
* `data/README.md` — detailed description of the dataset schema and annotation rules.

### Annotation

Every source unit is annotated so that each future chunk can carry rich metadata:

* `doc_id` — stable unique ID of the source document (e.g. `manual-robovac-r7`).
* `product_id` — product the content belongs to, or `all` for cross-product docs (policies).
* `doc_type` — one of the types above.
* `title`, `version`, `last_updated`, `language`.
* Additionally per type: `section` (manuals/policies), `code` + `severity` (error codes),
  `tags` (FAQ), `firmware_version` + `release_date` (release notes).

## 4. Design

### Architecture

```
                 ┌──────────────────────── offline: ingestion ────────────────────────┐
 data/raw/*  ──► │ loaders ─► chunker (per doc_type) ─► embeddings client ─► upsert   │ ──► Vector DB
                 └────────────────────────────────────────────────────────────────────┘     (Qdrant)
                                                                                              ▲
                 ┌──────────────────────── online: question answering ─────────────────┐     │
 User ─► UI ───► │ query ─► embeddings client ─► vector search (top-k, filters) ───────┼─────┘
   ▲             │                                   │                                 │
   │             │            prompt = system rules + retrieved chunks + question     │
   │             │                                   ▼                                 │
   └──── answer + sources ◄──────────────── LLM client (DIAL) ◄────────────────────────┘
                 └─────────────────────────────────────────────────────────────────────┘
```

### Components

1. **Data loaders & chunker** — read every source format, split it into semantically complete
   chunks (sections, rows, Q&A pairs, versions), prepend a short context header
   (product + document title + section) to each chunk text to improve embedding quality, and
   attach metadata.
2. **Embeddings client** — wraps the embedding model API, supports batching and retries; the same
   client is used for ingestion and for queries.
3. **Vector database** — stores vectors + payload (chunk text and metadata), cosine distance,
   HNSW index, payload index on `product_id` and `doc_type` for filtering.
4. **Ingestion script** — one command that (re)creates the collection, chunks the dataset, embeds
   it and uploads it; idempotent (deterministic chunk IDs, so re-running does not duplicate data).
5. **LLM client** — wraps the chat-completion API of EPAM DIAL (OpenAI-compatible), handles simple
   request/response and the RAG prompt.
6. **RAG pipeline** — query → embedding → top-*k* search (optional product filter, score
   threshold) → prompt assembly → LLM → answer with cited sources.
7. **UI** — Streamlit web app: chat window, product filter, top-*k* slider, an expandable panel
   showing the retrieved chunks with similarity scores, and a "compare with no-RAG answer" toggle
   to demonstrate the effect of retrieval.

### Prompting rules (grounding)

* Answer **only** using the provided context; if the context is insufficient, say so and suggest
  contacting Orbitra support.
* Retrieved chunks are numbered in the prompt (`[1] source: doc_id › section`), and the model cites
  them by number (`[1]`, `[2][4]`); the UI shows the matching numbered source list.
* Questions that are not about Orbitra products are politely declined.
* Keep answers short and actionable (numbered steps for procedures).

## 5. System technical details

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Vector DB | **Qdrant 1.20** (Docker image `qdrant/qdrant:v1.20.2`) | Free, local, native vector search + payload filtering, web dashboard on `:6333/dashboard`. Accessed via its REST API with `httpx` (the official `qdrant-client` pulls in `grpcio`, whose native DLL is blocked by Windows Application Control on the dev machine). |
| Provider | **Google Gemini** via its OpenAI-compatible endpoint (default); EPAM DIAL and OpenAI also supported | Switched with `PROVIDER` in `.env`; one `openai` SDK client for all of them. |
| Embeddings | `gemini-embedding-001` | 3072-dim vectors, cosine distance. Model name and dimension are configurable. |
| LLM | `gemini-3.1-flash-lite`, fallbacks `gemini-3.5-flash` → `gemini-3.8-flash` | Temperature 0.1 for factual answers. The free Gemini tier often returns 503 "model overloaded", so every call (including streaming) is retried and then falls back to the next model; a request timeout of 30 s keeps the UI responsive. The lite model was chosen as primary because it was the fastest and most available (~1 s); grounded answering does not need a larger model. |
| UI | Streamlit | Plus a minimal CLI for quick testing. |
| Config | `.env` file (`DIAL_API_KEY`, `DIAL_ENDPOINT`, model names, Qdrant URL) | Secrets are never committed (`.env.example` only). |
| Infrastructure | `docker-compose.yml` for Qdrant | Persistent volume for DB storage. |

Planned repository layout:

```
.
├── README.md                  # this file
├── data/
│   ├── README.md              # dataset schema & annotation rules
│   ├── raw/                   # source dataset (manuals, error codes, FAQ, policies, release notes)
│   └── eval/                  # evaluation questions
├── docker-compose.yml         # Qdrant
├── src/orbitra_rag/           # chunking, embeddings client, vector store, LLM client, RAG pipeline
├── scripts/                   # init_db, check_embeddings, ingest, eval_retrieval, check_llm
├── tests/                     # offline unit tests
├── app.py                     # Streamlit UI
├── requirements.txt
└── .env.example
```

## 6. How to run

Prerequisites: Python 3.11+, Docker Desktop (WSL2 backend on Windows), a Google Gemini API key
(free at https://aistudio.google.com) or a DIAL / OpenAI key.

```powershell
# 1. Vector DB (step 3)
docker compose up -d                       # Qdrant on http://localhost:6333

# 2. Python environment
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                           # installs the src/orbitra_rag package

# 3. Configuration
copy .env.example .env                     # then put your GEMINI_API_KEY into .env

# 4. Checks and data loading
python -m unittest discover -s tests -v    # offline unit tests (no API key needed)
python scripts/init_db.py                  # step 3: DB smoke test + create the 'orbitra_kb' collection
python scripts/check_embeddings.py         # step 4: live embeddings call + similarity matrix
python scripts/ingest.py                   # step 5: chunk -> embed -> upload the dataset (~1 min)
python scripts/eval_retrieval.py           # step 5: retrieval quality on the evaluation set
python scripts/check_llm.py                # step 6: simple request/response with the LLM
python scripts/check_llm.py --chat         # step 6: interactive streaming chat in the terminal

# 5. The RAG system
python -m streamlit run app.py             # steps 7-8: web UI on http://localhost:8501
python scripts/ask.py "My vacuum shows E06" --compare   # CLI: RAG answer + answer without RAG
```

> On Windows with Smart App Control, the `streamlit.exe` launcher may be blocked, so always use
> `python -m streamlit run app.py`.

### How a question flows through the system

1. **UI** (`app.py`): the user types a question, optionally picks a product filter and top-k.
2. **Query embedding** (`EmbeddingsClient.embed_query`): the question becomes a 3072-dim vector
   (the same model as for the dataset).
3. **Vector search** (`VectorStore.search`): Qdrant returns the top-k most similar chunks
   (cosine similarity, filtered by `product_id` plus cross-product `all` docs).
4. **Prompt + LLM** (`RAGPipeline.build_messages`, `LLMClient.stream`): system rules + the numbered
   chunks + the original question go to the LLM in one context window; the answer is streamed back
   to the UI together with the sources, similarity scores and timings.

The UI also has a **"Compare with LLM without RAG"** switch that asks the same model the same
question without context. For example, for *"My vacuum shows E06"* the plain LLM invents a cause (in
different runs "suction fan motor failure" or "brush roll obstruction"), while the RAG answer correctly says "LiDAR sensor blocked" and cites the error
code table.

### Retrieval quality

`scripts/eval_retrieval.py` on the 27 answerable evaluation questions (no product filter, top-5):

| Metric | Value |
|---|---|
| hit@1 | 88.9% |
| hit@3 | 100% |
| hit@5 | 100% |
| MRR@5 | 0.938 |

Out-of-scope questions still get similarity scores of 0.46–0.72, which overlap with relevant
results. A fixed score threshold therefore cannot reliably detect "no answer" cases, so this is left
to the grounding instructions of the LLM prompt.

### Implementation status

| Step | Status | Artifacts |
|---|---|---|
| 1. Project description | done | `README.md` |
| 2. Dataset | done | `data/` |
| 3. Local vector DB | done | `docker-compose.yml`, `src/orbitra_rag/vector_store.py`, `scripts/init_db.py` |
| 4. Embeddings client | done | `src/orbitra_rag/embeddings.py`, `src/orbitra_rag/providers.py`, `scripts/check_embeddings.py`, `tests/test_embeddings.py` |
| 5. Data ingestion | done | `src/orbitra_rag/chunking.py`, `scripts/ingest.py`, `data/processed/chunks.jsonl`, `scripts/eval_retrieval.py`, `tests/test_chunking.py` |
| 6. LLM client | done | `src/orbitra_rag/llm.py`, `scripts/check_llm.py`, `tests/test_llm.py` |
| 7. UI | done | `app.py` (Streamlit), `.streamlit/config.toml`, `scripts/ask.py` (CLI) |
| 8. RAG pipeline | done | `src/orbitra_rag/rag.py`, `tests/test_rag.py` |
| 9. Demo video | todo | |

## 7. Requirements

### Functional

* FR-1. The user can ask a free-text question about any Orbitra product through the UI.
* FR-2. The question is converted to an embedding and used for vector search in the DB.
* FR-3. The top-*k* most relevant chunks (optionally filtered by product) are passed to the LLM
  together with the question in one context window.
* FR-4. The answer is displayed with the list of sources (document, section, similarity score).
* FR-5. If no relevant information is found, the assistant explicitly says so instead of guessing.
* FR-6. The whole dataset can be (re)loaded into the DB with a single script.

### Non-functional

* NFR-1. Runs locally: DB in Docker, application in a Python virtual environment.
* NFR-2. Response time for a typical question ≤ ~5 s (dominated by the LLM call).
* NFR-3. Secrets are stored only in environment variables / `.env`.
* NFR-4. Ingestion is idempotent and reproducible.

## 8. Limitations

* **Synthetic data.** The dataset describes fictional products; it is small (9 source files,
  ~120 chunks) but representative of a real support knowledge base.
* **English only.** Documents are in English; questions in other languages may still work thanks to
  multilingual embeddings, but retrieval quality is not guaranteed.
* **Single-turn retrieval.** Each question is retrieved independently; follow-up questions that rely
  on chat history ("and what about the other one?") may retrieve poorly.
* **No re-ranking / hybrid search** in the baseline version (pure dense retrieval); exact-code queries
  like "E06" rely on the context header included in each chunk.
* **Context window budget.** Only top-*k* chunks (default 5) are sent to the LLM, so questions that
  need information spread across many documents may get incomplete answers.
* **External dependency.** Embedding and LLM calls require network access to the provider (Gemini by default) and a valid API key. Free-tier
  quotas and temporary model overload can slow down or fail requests; retries and fallback models
  mitigate but cannot fully remove this.
* Not a production system: no authentication, no conversation storage, no monitoring.


## 9. Advanced RAG: evaluation and enhancements (module 04)

The full research log (metrics, test conditions, baseline, iterations, conclusions) is in
[REPORT.md](REPORT.md). The headline metrics of every run are in [reports/history.md](reports/history.md).

**Automated evaluation.** 30 golden questions (with chunk-level gold labels) × 5 query conditions
(clean, noisy, typos, colloquial, Russian) = 150 cases. The harness measures retrieval (hit@k, recall,
MRR, context precision, with and without product filter) and end-to-end quality (LLM judge: correctness
0–5, faithfulness, refusals), latency, tokens and LLM calls. Embedding, LLM and reranker calls are cached
in `.cache/eval/`.

```powershell
python scripts/run_eval.py --run my-run                         # retrieval + end-to-end, default pipeline
python scripts/run_eval.py --run my-run --stage retrieval       # retrieval only (no LLM calls)
python scripts/run_eval.py --run my-run --pipeline rerank       # final configuration (needs requirements-rerank.txt)
python scripts/run_eval.py --run test --conditions clean,ru --questions q01,q08 --rpm 10
python -m unittest discover -s tests -v                         # offline unit tests
```

Pipeline variants (`--pipeline`): `baseline` (module 03), `prompt-v2` (iteration 1), `hybrid-bm25`,
`rewrite-replace`, `rewrite-fuse` (iteration 2, rejected), `prompt-v3`, `rerank` (iteration 3, final).

**Result.** The final configuration (dense top-10 → local cross-encoder `BAAI/bge-reranker-v2-m3` →
adaptive 1–5 chunks → prompt v3) raised context precision from 30.2% to 50.9% (+68%) at equal or better
recall, and the answer pass rate from 96.7% to 100%, with faithfulness and out-of-scope refusal at 100%.
The reranker is optional (`pip install -r requirements-rerank.txt`, CPU torch). In the Streamlit UI it is
the sidebar toggle **Re-rank with cross-encoder** (off by default; the slider then sets the maximum
number of chunks). The first use loads the model, and every answer takes about 2–4 s longer on a CPU.
