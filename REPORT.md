# Orbitra Assist — Advanced RAG: metrics, evaluation and enhancement report

> Practical task of module 04 (*Advanced RAG*). The system under test is **Orbitra Assist**, the RAG
> customer-support assistant built in module 03 (see `README.md`): Qdrant vector DB, Gemini
> embeddings (`gemini-embedding-001`, 3072 dims) and Gemini chat LLM, pure dense retrieval, top-5.
>
> This document is the single research log: kick-off (metrics and research setup), the baseline
> measurement and every enhancement iteration with its measurements and conclusions.
> The machine-generated numbers behind every table are in `reports/runs/<run>/report.md`,
> and `reports/history.md` compares all runs.

---

## Part 1. Kick-off

### 1.1 Business context and what the system has to deliver

Orbitra Assist answers customer questions about four smart-home products (robot vacuum, coffee
machine, air purifier, thermostat) from the official documentation: manuals, error-code tables, FAQ,
warranty / returns policies and firmware release notes.

| Aspect | What it means for the metrics |
|---|---|
| **Business value** | Deflect first-line support tickets: a customer who gets a correct, actionable answer does not call the hotline. The value is proportional to the share of questions answered *correctly*. |
| **Cost of an error** | High. A wrong instruction can damage a device (descaling with vinegar, detergent in the mop tank) or give a wrong warranty promise (legal/financial exposure). A wrong answer is worse than "please contact support". |
| **Who the users are** | Ordinary customers, not engineers. They write the way people write to support: greetings and stories around the question, typos, their own words instead of the manual's vocabulary ("the spinning thing on top" instead of "LiDAR cover"), sometimes not in English. The knowledge base is English-only. |
| **UX expectations** | Answer within a few seconds (NFR-2 of the original project: ≤ ~5 s), with citations the customer can check. The default UI has **no product filter** (customers rarely set it). |
| **Cost** | Free-tier / pay-per-token LLM: every extra LLM call per question costs money and latency. |

### 1.2 Candidate metrics

Following the *RAG Testing* checklist (answer quality, security, performance, other) and RAGAS-style
metrics from the course material, these metrics were considered:

| Layer | Metric | What it shows | Link to business value |
|---|---|---|---|
| Retrieval | **Context hit@k** (chunk-level) — a chunk that contains the answer is in the top-k | Whether the LLM *can* answer at all | Upper bound for correct answers; no context → refusal or hallucination |
| Retrieval | Context recall@k — share of all gold chunks in the top-k | Completeness of the context for multi-part answers | Complete answers (e.g. warranty + Care+ exception) |
| Retrieval | MRR@k / hit@1 | How high the right chunk is ranked | Position bias of the LLM, ability to use smaller k (cost) |
| Retrieval | Context precision | Noise in the context | Distraction of the LLM, tokens |
| Generation | **Answer correctness** (judge 0–5 vs the expert reference; *pass* = score ≥ 4) | Did the customer get a correct, usable answer | Directly = ticket deflection |
| Generation | Faithfulness / groundedness | Every claim is supported by the retrieved context | Hallucination risk (cost of error) |
| Generation | Out-of-scope refusal rate | Declines questions the KB cannot answer | Avoids invented prices, products, policies |
| Generation | False refusal rate | Says "I don't know" although the KB has the answer | Lost deflection, frustrated customer |
| System | Latency p50 / p95 | Responsiveness | UX (NFR-2) |
| System | Tokens and LLM calls per answer | Running cost | Economic feasibility |
| System | Error rate (provider failures) | Availability | Reliability |
| Security | Prompt-injection resistance, data access | Out of scope for this task (public KB, no tools, no user data) | — |

### 1.3 Selected target metrics

Two metrics are selected as the **targets to improve**; the rest are **guardrails** that must not degrade.

> *Update after the baseline (§2.4) and iteration 2 (§4.5):* both metrics turned out to be saturated
> on this system (99.3% and 96.7% in the baseline), so they became guardrails. The improvement target
> of iteration 3 is **M3, context precision at constant recall** (§5.1). It is listed in §1.2 and was
> measured from the baseline on.

**M1 — Robust context hit@5 (RAG subsystem metric).**
Share of answerable questions for which at least one gold chunk (a chunk that contains the expected
answer) is among the 5 chunks sent to the LLM, averaged over all five query conditions (§1.4), with
**no product filter** (the default UI setting).

*Why this one:* the LLM sees exactly the top-5 chunks, so hit@5 is the precondition for every correct
answer — when the right chunk is missing, the best possible outcome is "please contact support".
It is cheap and deterministic to measure, so it is suitable for fast iteration. It is measured at
**chunk level** on purpose: the module-03 evaluation was document-level (is *any* chunk of the
expected document retrieved?) and was already saturated (hit@3 = 100%) because a manual is one large
document — it could not show the weaknesses customers actually experience. MRR@5 and recall@5 are
reported alongside as diagnostic metrics.

**M2 — Answer pass rate (end-to-end metric).**
Share of all cases (answerable + out-of-scope questions, all conditions) where an LLM judge scores the
answer ≥ 4 on the 0–5 scale used for SME scoring in the course material (4 = acceptable, 5 = fully
correct; for out-of-scope questions a polite refusal scores 5 and an invented answer 0).

*Why this one:* it is the closest measurable proxy of the business value (a correct, usable answer
= a deflected ticket) and it catches what retrieval metrics cannot: a correct chunk that the LLM
ignored, a refusal despite a good context, or a hallucination.

**Guardrails** (reported every run, must not get worse without a conscious trade-off):
faithfulness, out-of-scope refusal rate (should stay 100%), false refusal rate, latency p50/p95,
tokens per answer and LLM calls per answer (cost).

### 1.4 Operational conditions

Each of the 30 golden questions (27 answerable + 3 out-of-scope, `data/eval/eval_questions.jsonl`)
is asked in five conditions, giving **150 cases** per run:

| Condition | How it is produced | What real-world situation it models |
|---|---|---|
| `clean` | the original question | well-formed question in the manual's vocabulary |
| `noisy` | generated: random greeting / personal story before and thanks after the question (seeded) | "Hello! My name is Alex, I have two cats… my robot vacuum says E06…" — noise in the query |
| `typos` | generated: lower-case, no punctuation, character typos in ~30% of words (codes like `E06` kept) (seeded) | fast typing on a phone |
| `colloquial` | hand-written paraphrase that avoids the documentation's key terms | different vocabulary of users and documents ("spinning thing on top" = LiDAR cover) |
| `ru` | hand-written Russian translation | non-English customer, English-only KB |

Retrieval is additionally measured **with and without the product filter** (`product_id` of the
question), the two settings available in the UI. The end-to-end stage uses the default UI settings
(no filter, top-5).

### 1.5 Golden dataset

* `data/eval/eval_questions.jsonl` — 30 questions with expert reference answers, the expected
  documents and, new in this module, **`expected_chunks`**: the IDs of all chunks that contain the
  answer (1–3 per question, manually labelled against `data/processed/chunks.jsonl`).
* `data/eval/query_variants.jsonl` — hand-written `colloquial` and `ru` variants of every question.
* Generated variants (`noisy`, `typos`) are deterministic: the random generator is seeded with the
  question ID, so every run measures exactly the same 150 queries.

### 1.6 Automated test environment

```
src/orbitra_rag/evaluation/
├── dataset.py   # golden questions x 5 conditions -> 150 EvalCase objects
├── metrics.py   # hit@k, recall@k, reciprocal rank, percentiles (pure functions, unit-tested)
├── judge.py     # LLM-as-a-judge: correctness 0-5, faithful, refused (JSON verdict)
├── cache.py     # on-disk cache of embeddings and LLM calls + requests-per-minute throttle
├── runner.py    # retrieval stage (2 filter modes) and end-to-end stage, aggregation per condition
└── report.py    # reports/runs/<run>/report.md + reports/history.md
scripts/run_eval.py   # CLI
tests/test_evaluation.py
```

```powershell
python scripts/run_eval.py --run baseline                    # retrieval + end-to-end, all conditions
python scripts/run_eval.py --run baseline --stage retrieval  # retrieval only (no LLM calls)
python scripts/run_eval.py --run try --conditions clean,ru --questions q01,q08 --stage e2e
```

Design decisions:

* **The real system is measured**: the same `RAGPipeline`, Qdrant collection, prompts and models
  as the UI; the harness only wraps the embeddings / LLM clients with a cache.
* **Cache** (`.cache/eval/`, not committed): the key contains the model name(s), temperature and the
  full prompt, so a re-run of an unchanged configuration costs nothing, and a change (new prompt,
  new retrieval result → new context) is always recomputed. This keeps the free-tier quota usage low
  and makes runs reproducible.
* **Judge**: a separate, stronger model (`gemini-3.5-flash`, temperature 0, with fallbacks) receives
  the question, the expert reference, the retrieved context and the answer, and returns a JSON verdict.
  The model that answered each case and the model that judged it are stored in the records.
* **Every run stores its configuration** (pipeline variant, models, top-k, prompt hash) next to the
  results, so any number in this report can be traced back to the exact setup.
* Latency = sum of the pipeline step timings (retrieval + every LLM call). For cached LLM calls the
  latency of the original call is reused; embedding time of cached queries is not counted (≈0.3–0.5 s
  in reality, identical for all variants).

### 1.7 Limitations of the methodology

* The dataset is small (30 questions → 150 cases): one case is 0.67 pp of M2, so differences of a
  few points are within noise. Conclusions are drawn only from consistent, larger changes and are
  checked per condition.
* The judge is an LLM of the same family as the generator (possible self-preference bias); a sample
  of verdicts is reviewed manually for every run.
* `noisy` and `typos` are synthetic; `colloquial` and `ru` were written by one person.
* Free-tier availability: when the primary model is overloaded, a fallback model answers; the
  answering model is recorded for every case.

---

## Part 2. Baseline measurement (run `baseline`)

System as delivered in module 03: dense retrieval only (Qdrant, cosine, `gemini-embedding-001`),
top-5, no query preprocessing, generator `gemini-3.1-flash-lite` (fallbacks `gemini-3.5-flash`,
`gemini-3.8-flash`), judge `gemini-3.1-flash-lite` at temperature 0. Full report:
`reports/runs/baseline/report.md`.

### 2.1 Retrieval (no product filter, 27 answerable questions × 5 conditions)

| Condition | hit@1 | hit@3 | **hit@5 (M1)** | recall@5 | MRR@5 |
|---|---|---|---|---|---|
| clean | 88.9% | 100.0% | 100.0% | 94.4% | 0.938 |
| noisy | 81.5% | 100.0% | 100.0% | 94.4% | 0.901 |
| typos | 96.3% | 96.3% | 100.0% | 94.4% | 0.972 |
| colloquial | 88.9% | 96.3% | 96.3% | 90.7% | 0.920 |
| ru | 92.6% | 100.0% | 100.0% | 94.4% | 0.957 |
| **ALL** | **89.6%** | **98.5%** | **99.3%** | **93.7%** | **0.938** |

With the product filter the numbers are identical: the filter changes only lower-ranked chunks
(12 of 150 result lists differ), it never changes whether / where the gold chunk is found.

Context precision (share of the retrieved chunks that are gold chunks): **@1 = 89.6%, @3 = 48.9%,
@5 = 30.2%** — on average 3.5 of the 5 chunks sent to the LLM are not needed for the answer.

### 2.2 End-to-end (no product filter, top-5, 30 questions × 5 conditions = 150 cases)

| Condition | **pass rate (M2)** | correctness 0–5 | faithfulness | OOS refusal | false refusal | latency p50 / p95 | tokens / answer |
|---|---|---|---|---|---|---|---|
| clean | 96.7% | 4.83 | 100% | 100% | 3.7% | 0.80 / 17.8 s | 976 |
| noisy | 96.7% | 4.83 | 100% | 100% | 3.7% | 0.76 / 14.4 s | 1049 |
| typos | 96.7% | 4.87 | 100% | 100% | 3.7% | 0.76 / 21.4 s | 999 |
| colloquial | 93.3% | 4.73 | 100% | 100% | 7.4% | 0.78 / 15.1 s | 1054 |
| ru | 100.0% | 4.90 | 100% | 100% | 0.0% | 0.79 / 6.0 s | 1035 |
| **ALL** | **96.7%** | **4.83** | **100%** | **100%** | **3.7%** | **0.79 / 15.1 s** | **1023** |

All 5 failed cases (judge verdicts reviewed manually and confirmed):

| Case | Score | Root cause |
|---|---|---|
| `q15` clean / noisy / typos / colloquial | 3 | **Over-cautious generation.** Context says "recommended for rooms up to 45 m²"; the model answers "recommended up to 45 m², *I do not have information about a 60 m² room*, contact support" instead of concluding that 60 m² exceeds the recommendation. Rule 3 of the system prompt ("never guess") suppresses simple, fully grounded reasoning. Systematic: 4 of 5 conditions. |
| `q23` colloquial | 0 | **Retrieval miss → false refusal.** "If the purifier cartridge or the robot's dust filter wears out, do you swap it for free?" retrieves spare-parts and filter-FAQ chunks, not *Warranty › What is not covered*. The only retrieval miss of the whole run. |

### 2.3 Observations

1. **Retrieval is much more robust than expected.** `gemini-embedding-001` handles noise, typos,
   paraphrases and even Russian queries against the English KB: M1 = 99.3%, the worst condition
   (colloquial) is 96.3%. The weakest spot is *ranking*, not *recall*: under `noisy` the gold chunk is
   first only in 81.5% of cases (greetings and stories pull the query embedding towards unrelated
   chunks), and in general 70% of the context is noise.
2. **The generator, not the retriever, causes most failures**: 4 of 5 failures have the right chunk
   in the context (context hit 99.3% vs pass rate 96.7%). The failure mode is a *false refusal*
   (3.7% of answerable cases), never a hallucination (faithfulness 100%, out-of-scope refusal 100%).
3. **Tail latency is a system problem.** p50 is 0.8 s, but p95 is 15 s and the worst cases take
   35–69 s: when the free-tier primary model is overloaded, the client waits for the 30 s timeout
   before falling back. During the first pass 4 of 150 requests (2.7%) failed even after all
   fallbacks; they were re-run for the quality metrics (the harness now waits out outages, see 2.5).
   This is a provider/infrastructure issue, outside the RAG subsystem, and is listed as a
   recommendation rather than an iteration target.
4. **Cost**: ~1 000 tokens and exactly 1 LLM call per answer.

### 2.4 Milestone conclusions and re-targeting

* **M2 (answer pass rate) stays the primary target.** Its failures are concrete and systematic, and
  every remaining point is a customer who did not get help.
* **M1 as defined (hit@5) is saturated (99.3%)** and cannot show an improvement on this knowledge
  base; it becomes a **guardrail** (must stay ≥ 99%). The retrieval-side target becomes **ranking
  quality — hit@1 / MRR@5** (89.6% / 0.938, worst under `noisy`): a sharper ranking is what allows
  sending fewer chunks to the LLM (context precision is only 30%), which lowers tokens per answer
  and the chance that an irrelevant chunk distracts the model.
* Planned iterations, ordered by expected value per cost:
  1. **Generation**: rework the grounding rules of the system prompt so that the model draws simple
     conclusions that follow from the context (comparisons with stated limits, combining two
     chunks) while still refusing when facts are missing. Target: false refusal → 0, M2 ↑; risk to
     watch: faithfulness and out-of-scope refusal must stay at 100%. No extra cost.
  2. **Retrieval**: hybrid search (dense + BM25 with reciprocal rank fusion, as recommended in the
     course material: "do not trust embeddings, use multiple search strategies") to improve hit@1 /
     MRR, then check whether top-k can be reduced from 5 to 3 without losing M1/M2. No extra LLM call.
  3. Optionally, depending on the results: query preprocessing (step-back / rewrite) for the
     `noisy` and `colloquial` conditions — weighed against its cost (+1 LLM call per question).

### 2.5 Changes to the test environment during the baseline

* The judge was first configured as `gemini-3.5-flash` with fallbacks. On the free tier it answered
  429/503 most of the time, so verdicts came from a mix of models. The judge is now pinned to **one
  model without fallback** (`JUDGE_MODEL`, default `gemini-3.1-flash-lite`, temperature 0) so that
  runs are comparable; the bias risk of judging with the generator's model family is mitigated by the
  manual review of every failed case.
* Provider outages (all models timed out) are waited out and retried by the harness; remaining
  provider failures are reported as `error rate` and excluded from the quality metrics.
* Dataset fix: the `colloquial` variant of `q09` narrowed the question to "bitter coffee" only,
  while the reference answer covers both directions of the grind adjustment, so a correct answer
  was penalised. The variant was rewritten to keep the scope of the original question; the
  baseline above was re-measured with the fixed dataset.

---

## Part 3. Iteration 1 — grounded-reasoning system prompt (run `iter1-prompt-v2`)

### 3.1 Choice and rationale

The baseline showed that the generator, not the retriever, causes most failures: 4 of 5 failed cases
had the right chunk in the context and failed because of a *false refusal* (§2.2). The cause is rule 3
of the module-03 system prompt — "If the context does not contain the answer, say clearly that you do
not have this information… **Never guess**" — which the model applied to anything that is not written
literally: "recommended for rooms up to 45 m²" did not let it answer "is it enough for 60 m²?".

A prompt change was chosen first because it targets the biggest measured loss, costs no extra LLM
call or infrastructure, and is cheap to revert. The risk is symmetric: loosening "never guess" could
let the model invent facts, so faithfulness and out-of-scope refusal (both 100% in the baseline) are
the guardrails to watch.

### 3.2 Enhancement

`SYSTEM_PROMPT_V2` (`src/orbitra_rag/rag.py`; v1 is kept, and the evaluated variant is selected with
`--pipeline baseline | prompt-v2`, so both stay reproducible):

* **Separates reasoning from missing facts.** New rule: if the answer *follows logically* from the
  documents — comparing the customer's number with a stated limit, applying a stated rule or period to
  the customer's situation, combining facts from several documents — state the conclusion and cite
  the facts it is based on; do not say information is missing when it can be derived. The refusal rule
  now applies only when the *facts needed* are absent.
* **Keeps the hard boundary explicit**: never invent codes, numbers, prices, dates or procedures that
  are not in the documents.
* **Direct answer first** (yes / no / value / action), then details, and **cover every part or
  condition** of the question (targets incomplete answers such as the grind-setting case).

Retrieval is unchanged, so the retrieval metrics are identical to the baseline by construction.

### 3.3 Results

| Metric (all 150 cases) | baseline | iter1-prompt-v2 | Δ |
|---|---|---|---|
| **M2 answer pass rate** | 96.7% | **100.0%** | **+3.3 pp** (5 → 0 failures) |
| mean correctness (0–5) | 4.83 | 4.93 | +0.10 |
| false refusal (answerable) | 3.7% | **0.0%** | −3.7 pp |
| faithfulness | 100% | 100% | = |
| out-of-scope refusal | 100% | 100% | = |
| context hit@5 (M1 guardrail) | 99.3% | 99.3% | = |
| tokens / answer | 1 023 | 1 185 | +16% |
| answer length | 310 chars | 381 chars | +23% |
| latency p50 / p95 | 0.79 / 15.1 s | 1.15 / 20.1 s | see below |

Per condition the pass rate is 100% everywhere (baseline: 96.7 / 96.7 / 96.7 / 93.3 / 100% for
clean / noisy / typos / colloquial / ru). Case-level comparison: 7 cases improved (all four `q15`,
`q23` colloquial, `q09` clean, `q11` noisy), **no case got worse**.

Manual review of the changed cases:

* `q15` (all conditions) — now: "No, the AirPure A5 is not recommended for a 60 m² living room. It is
  designed for rooms up to 45 m² [1][2][3]; 60 m² exceeds this limit." Exactly the intended behaviour.
* Out-of-scope questions are still refused in all 15 cases ("I do not have information regarding
  whether Orbitra sells a dishwasher…"): the looser rule did not cause invention.
* `q23` colloquial — **passed, but for a weak reason.** Retrieval still misses *Warranty › What is
  not covered*; the model concluded "no free replacement" from the fact that filters are sold in the
  store. The conclusion happens to be right, but it rests on an indirect premise. This is the risk
  side of the new rule, and it is a retrieval problem the prompt cannot solve.

Cost and latency: tokens grew by 16% (+~150 prompt tokens for the longer rules, +23% longer answers
because of the "direct answer first, then details" structure). Latency grew too, but this run took
place during heavy provider overload (frequent time-outs of the primary model and 429/503 on the
fallbacks; 6.7% of requests needed an outage retry, which is what "LLM calls/answer 1.07" shows), so
the latency difference is dominated by infrastructure and is not attributable to the prompt; only the
longer output (~+70 chars ≈ +20 output tokens) adds real generation time, well under 0.1 s.

### 3.4 Milestone conclusions

* **Iteration 1 is accepted**: M2 reached 100% on the golden set with no regressions and with the
  hallucination guardrails intact, at the price of +16% tokens.
* **M2 is now saturated on this dataset** and can no longer discriminate between variants; it remains
  a regression guardrail. Remaining real weaknesses are on the retrieval side:
  the `q23` colloquial miss (answered only by indirect inference), hit@1 of 81.5% under `noisy`, and
  a context precision of 30% — 70% of the context the LLM pays for is irrelevant.
* **Next iteration — retrieval ranking and cost**: hybrid dense + BM25 search with reciprocal rank
  fusion. Target: hit@1 / MRR@5 ↑ (especially `noisy`, `colloquial`), with M1 ≥ 99.3% and M2 = 100%
  as guardrails; then evaluate whether a sharper ranking allows top-k = 3 to win back the token cost
  of iteration 1.

---

## Part 4. Iteration 2 — retrieval ranking and context cost

### 4.1 Goal

After iteration 1 the answer pass rate is 100% and the remaining weaknesses are on the retrieval
side: ranking under `noisy` (hit@1 81.5%), the `q23` colloquial miss, and a context precision of only
30% at top-5, which is also where the +16% token cost of iteration 1 comes from. Target metrics of this
iteration: **hit@1 / MRR@5** (ranking), and, if ranking allows it, **tokens per answer** through a
smaller top-k. Guardrails: M1 hit@5 ≥ 99.3%, M2 = 100%, faithfulness and out-of-scope refusal 100%.
Generation is the iteration-1 prompt (v2) in every candidate.

Candidates were screened first on the retrieval stage, which costs no generation/judge calls, and only
a candidate that improves retrieval goes to the full end-to-end run.

### 4.2 Candidate A — hybrid search: dense + BM25 with Reciprocal Rank Fusion (rejected)

*Rationale.* The course material recommends not relying on embeddings alone and combining them with a
lexical retriever: BM25 is exact on rare tokens (error codes, product and feature names) that an
embedding may blur. Implementation: `src/orbitra_rag/hybrid.py` — an in-memory BM25 index over the
same 116 chunks (`data/processed/chunks.jsonl`), product filter applied to both retrievers, RRF
fusion `Σ weight / (k + rank)`; pipeline `hybrid-bm25`.

*Parameter sweep* (top-N candidates per retriever 10/20/30, RRF k 10/30/60, BM25 weight 0.3/0.5/1.0,
plus two gated variants), retrieval stage, no product filter, 135 answerable cases:

| Retriever | hit@1 | hit@3 | hit@5 | MRR@5 | hit@1 colloquial | hit@1 ru |
|---|---|---|---|---|---|---|
| dense only (baseline) | **89.6%** | 98.5% | **99.3%** | **0.938** | **88.9%** | **92.6%** |
| BM25 only | 44.4% | 67.4% | 79.3% | 0.575 | 25.9% | 25.9% |
| RRF, equal weights (k=60, N=20) | 77.8% | 89.6% | 91.1% | 0.837 | 51.9% | 74.1% |
| RRF, best (k=10, N=30, BM25 weight 0.3) — full run `iter2-hybrid-bm25` | 84.4% | 98.5% | 98.5% | 0.909 | 70.4% | 85.2% |
| BM25 only for Latin-script queries (weight 0.3) | 85.9% | 99.3% | 99.3% | 0.920 | 70.4% | 92.6% |
| BM25 only on code tokens like `E06`, `C4` (weight 0.3) | 83.7% | 96.3% | 97.0% | 0.897 | 88.9% | 85.2% |

*Why it fails here.* BM25 helps exactly where expected — clean/noisy queries containing the
documentation's words (`noisy` hit@1 81.5% → 85–89%) — but it is useless for the two conditions the
system is meant to be robust to: `colloquial` (the customer's words are not in the documents, BM25 hit@1
26%) and `ru` (no shared vocabulary with an English KB, 26%). In RRF every BM25 vote for a wrong chunk
pushes the dense result down, so overall ranking gets worse in every configuration. The embedding model
(`gemini-embedding-001`, multilingual) is strong, the KB is small, and every chunk carries a context
header with product and section names, so the "lexical gap" that hybrid search closes in large
technical corpora barely exists here. Error codes are already found by the dense retriever (all
error-code questions are hit@1 in the baseline). **Rejected**: no gain on the target metric, loss on the
guardrail.

### 4.3 Candidate B — LLM query rewriting (rejected)

*Rationale.* Pre-retrieval query transformation (rewriting / step-back, as in the course material)
should remove the noise, fix typos, translate to English and map the customer's words to the
documentation's vocabulary before the embedding is computed. Implementation:
`src/orbitra_rag/query_rewrite.py` — one extra LLM call (`gemini-3.1-flash-lite`) with a prompt that
lists the products, their components and error-code ranges and asks for one short English search
query; the answer is still generated for the original question. Two modes: `replace` (search only with
the rewritten query) and `fuse` (RRF of the original and the rewritten query, so a bad rewrite cannot
lose what the original found).

| Variant (retrieval stage) | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | hit@1 noisy | hit@1 colloquial |
|---|---|---|---|---|---|---|---|
| dense, original query (baseline) | 89.6% | **98.5%** | **99.3%** | 93.7% | 0.938 | 81.5% | 88.9% |
| `rewrite-replace` | **93.3%** | 95.6% | 96.3% | 92.0% | **0.946** | **92.6%** | **92.6%** |
| `rewrite-fuse` | 89.6% | 97.0% | 99.3% | **95.2%** | 0.937 | 85.2% | 85.2% |

*Observations.* Rewriting does what it promises for robustness: the five variants of a question
collapse into practically the same query (e.g. all five variants of `q04` → "RoboVac R7 side brush
replacement frequency"; Russian `q23` → "warranty coverage for filters"), so hit@1 becomes almost equal
across conditions (92.6–96.3%) and `noisy` hit@1 rises by 11 pp. But the rewrite also *drops
information*: "where is the serial number on the RoboVac R7" becomes "RoboVac R7 serial number
location", and the chunk that actually holds the answer (*Contacting support*, which says where to find
the serial number) falls out of the top-5 in 4 conditions; "how do I reset Wi-Fi" becomes "Wi-Fi reset
instructions" and now ranks *Factory reset* first. `q23` colloquial is still missed (the rewrite keeps
the customer's long description). Fusing both queries removes the losses and the gains together.

*Cost.* +1 LLM call per question (+ a few hundred tokens, +0.5–1 s, and on the free tier one more request
that can time out or hit the quota).

*Decision.* **Rejected for now**: a +0.008 MRR gain with −3 pp hit@5 does not justify doubling the LLM
calls on a system that already answers 100% of the golden set correctly. It remains the most promising
option if real traffic turns out noisier or more multilingual than this dataset (its strength is the
equalisation across conditions).

### 4.4 Candidate C — smaller context: top-k 5 → 3 (rejected, finding kept)

*Rationale.* Since neither A nor B improves the ranking of the dense retriever, the remaining lever is
cost: dense hit@3 is already 98.5% (vs 99.3% at top-5: only `q27` under `typos` drops to rank 4; `q23`
colloquial is missed at any k), while the context precision at top-5 is only 30%. Sending 3 instead of
5 chunks should cut the context tokens and win back the cost of iteration 1. Run `iter2-topk3`
(`--pipeline prompt-v2 --top-k 3`, full end-to-end; finished with a second API project after the first
one hit the free-tier daily quota of 500 requests per model).

| Metric (all 150 cases) | iter1 (v2, top-5) | iter2-topk3 (v2, top-3) | Δ |
|---|---|---|---|
| tokens / answer | 1 185 | **921** | **−22%** (also −10% vs. the baseline's 1 023) |
| M2 answer pass rate | **100.0%** | 98.0% | −2.0 pp (3 failures) |
| context hit (in the k chunks sent) | 99.3% | 98.5% | −0.7 pp |
| faithfulness | **100%** | 98.0% | −2.0 pp |
| **out-of-scope refusal** | **100%** | **86.7%** | **−13.3 pp (guardrail breached)** |
| false refusal | 0.0% | 0.7% | +0.7 pp |
| latency p50 / p95 | 1.15 / 20.1 s | 1.28 / 18.7 s | provider-dominated, no real difference |

The three failures, reviewed manually:

* `q27` typos (score 0) — expected: the chunk with the serial-number location is at rank 4 and is cut
  off, so the model correctly says it has no information. A pure recall loss of the smaller k.
* `q28` noisy and `q28` ru (score 1) — *"Does Orbitra sell a dishwasher?"* is now answered **"No, Orbitra
  does not sell dishwashers"**, followed by the list of the four products, which the model took from the
  system prompt, not from the context. With top-5 the same prompt declined ("there is no information
  about dishwashers in the documentation"). This is a **latent weakness of the iteration-1 prompt**:
  rule 3 ("state the conclusion when it follows from the documents") is applied to the *absence* of
  information — "the documents do not mention a dishwasher" became "Orbitra does not sell one". The
  conclusion is plausible, but it is not grounded, and for questions about products, prices or policies
  such negative conclusions are exactly the kind of false promise the system must not make. With 5
  chunks the extra (irrelevant) context apparently made the "nothing about it here" reading more likely;
  with 3 chunks the model reasoned from the product list instead.

*Decision.* **Rejected for now**: −22% tokens is attractive, but the hallucination guardrail is broken.
The negative-inference weakness is not specific to top-3 — it was hidden by a favourable sample in
iteration 1 — and has to be fixed in the prompt before a smaller context can be reconsidered.

### 4.5 Milestone conclusions of iteration 2

* **No change goes into the system in this iteration.** The production configuration stays
  iteration 1 (dense retrieval, top-5, prompt v2). All three candidates were measured with the same
  harness and rejected on data, which is the purpose of having the harness: none of the textbook
  improvements helps *this* system on *this* load profile.
  * Hybrid BM25 + RRF — worse ranking (MRR 0.909–0.920 vs 0.938), useless for colloquial and Russian queries.
  * LLM query rewriting — more uniform ranking across conditions (hit@1 93.3%), but loses recall (hit@5
    96.3%) and doubles the LLM calls. Kept in the code as the first option if real traffic is noisier.
  * Top-k 3 — −22% tokens, but breaks the out-of-scope refusal guardrail.
* **New risk found**: prompt v2 can turn "not in the documents" into a confident negative answer for
  out-of-scope questions (2 of 15 out-of-scope cases at top-3). Since iteration 1 already showed 15/15
  correct refusals at top-5, this is a variance-level risk, but in a high-cost failure category.
* The infrastructure findings are confirmed again: free-tier quota (500 requests/model/day) and
  overload (time-outs and 429/503 in every run) dominate latency and limit how many variants can be
  evaluated per day. The answer cache made the screening affordable: every unchanged configuration was
  re-measured at zero cost.
* **Next iteration (3)**: prompt v3 — keep the grounded-reasoning rule but explicitly forbid conclusions
  from the absence of information ("if the documents do not mention a product, feature or service, say
  that you have no information about it; never state that it does not exist or is not offered"), then
  re-evaluate at top-5 (must keep M2 = 100%, out-of-scope refusal = 100%) and at top-3 (to win back the
  token cost).

---

## Part 5. Iteration 3 — cross-encoder re-ranking with adaptive context size

### 5.1 Why the target metric changes, and to which metric

The task asks to raise one truly valuable metric by at least 30% above normal fluctuations. The
baseline made it clear that the two kick-off metrics cannot show that on this system: M1 (context
hit@5) was 99.3% and M2 (answer pass rate) 96.7%, so even a perfect system could raise them by only
0.7% and 3.4% relatively. Iteration 1 used up that headroom (M2 = 100%). Iteration 2 confirmed it with
three candidates that moved nothing measurable. Saturated metrics are kept as **guardrails**. The
improvement target has to be a metric that (a) matters for the business, (b) has real headroom and
(c) can be measured with low noise.

**M3 — context precision at constant recall** meets all three:

* *Definition.* For each answerable case: the share of the chunks actually sent to the LLM that are
  gold chunks (they contain the answer), averaged over 135 answerable cases (27 questions × 5
  conditions), no product filter. The kick-off defined it as a diagnostic (§1.2); the baseline measured
  it at **30.2%**: on average 3.5 of the 5 chunks sent are irrelevant.
* *Valuable.* Every irrelevant chunk is paid for in tokens on every question and adds latency. It also
  distracts the generator: iteration 2 showed that the *composition* of the context changes behaviour
  (the dishwasher case), and the course material lists noisy context and "lost in the middle" as the
  classic causes of wrong RAG answers.
* *Cannot be gamed.* Precision alone rises trivially by sending fewer chunks: dense top-3 gives 48.9%
  (+62%), but it loses answers (hit 98.5%, recall 91.5%, and in iteration 2 the end-to-end guardrails
  broke). So M3 counts **only if context hit stays ≥ 99.3% and context recall ≥ 93.7%** (baseline
  values), and the end-to-end guardrails hold: M2 = 100%, faithfulness and out-of-scope refusal = 100%.
* *Low noise.* Retrieval and re-ranking are deterministic (embeddings and reranker scores are fixed, so
  a re-run gives identical numbers). The only "normal fluctuation" is the choice of questions, so
  significance is estimated with a cluster bootstrap over questions (the 5 variants of a question form
  one cluster, because they are not independent).

**Goal: M3 ≥ 39.3% (+30%) with hit ≥ 99.3%, recall ≥ 93.7%, and the lower bound of the 95% CI of the
relative gain above +30%.**

### 5.2 Choice of technique

Iteration 2 explains *why* cheaper options fail. Dense retrieval already finds the answer (hit@5
99.3%), but a bi-encoder scores the query and each chunk **separately**, so it cannot tell "the E06 row"
from "the E01 row" well enough to order them or decide how many are needed. A fixed k is the same for
"what does C4 mean" (one row is enough) and "is my battery covered after 18 months" (two policy sections
are needed). Two things are needed together:

1. **A relevance judgement that reads the query and the chunk jointly.** That is a cross-encoder
   re-ranker (two-stage retrieval: cheap recall by the vector DB, precise scoring of the top
   candidates). Here it is `BAAI/bge-reranker-v2-m3`: multilingual, so it works for the Russian queries,
   which BM25 could not handle in iteration 2. It runs **locally** (`sentence-transformers`, CPU), so it
   uses no LLM API quota, which was the bottleneck in iteration 2.
2. **An adaptive context size** instead of a fixed top-k. A chunk is sent only if its reranker score is
   at least 2% of the best score (relative cut-off), at least 1 and at most 5 chunks. The relative cut
   adapts to the query: a confident match (score 0.93) drops weak candidates (0.025), and for a hard
   query, where all scores are low, several candidates are kept.

Implementation: `src/orbitra_rag/rerank.py` (`RerankRAGPipeline`, `select_context`), reranker scores
cached in `.cache/eval/rerank.jsonl` by `CachedReranker`. Pipeline `rerank`: dense top-10 candidates →
rerank → cut-off; generation uses prompt v3 (§5.5). Optional dependencies are in
`requirements-rerank.txt`.

### 5.3 Choosing the parameters without fitting the test set

The cut-off and the number of candidates were chosen on **half of the questions** (odd ids, 14
questions × 5 conditions). The rule: maximal precision, provided hit and recall are not below dense top-5
on that half. The other half (even ids, 13 questions) was used only to check the choice.

| Variant (no filter) | Tune half: hit / recall / precision | Held-out half: hit / recall / precision | Chunks sent |
|---|---|---|---|
| dense top-5 (baseline) | 98.6% / 95.0% / 32.6% | 100% / 92.3% / 27.7% | 5.00 |
| dense top-3 | 97.1% / 92.6% / 52.9% | 100% / 90.3% / 44.6% | 3.00 |
| rerank, fixed top-5 | 98.6% / 97.9% / 33.4% | 100% / 97.7% / 29.8% | 5.00 |
| rerank, absolute threshold 0.5 | 97.1% / 79.5% / 92.8% | 90.8% / 78.5% / 84.2% | 1.44 |
| rerank, absolute threshold 0.02 | 97.1% / 92.9% / 68.9% | 93.8% / 91.0% / 53.2% | 2.93 |
| rerank, relative 0.05 | 97.1% / 95.2% / 67.1% | 100% / 95.6% / 56.8% | 3.03 |
| rerank 20 candidates, relative 0.02 | 98.6% / 97.9% / 56.8% | 100% / 97.2% / 42.8% | 3.73 |
| **rerank 10 candidates, relative 0.02 (chosen)** | **100% / 98.6% / 57.7%** | **100% / 92.6% / 43.5%** | **3.58** |

Absolute thresholds always lose hits. Some queries get low scores even for the right chunk (colloquial
paraphrases), so a fixed probability cut throws them away. The relative cut avoids that. 10 instead of
20 candidates was chosen on the tune half as well, and it halves the reranker cost (latency, §5.6).

### 5.4 Result on the target metric (run `iter3-rerank`, retrieval stage, all 135 answerable cases)

| Condition | dense top-5: precision / recall / hit | rerank: precision / recall / hit | chunks sent |
|---|---|---|---|
| clean | 30.4% / 94.4% / 100% | 49.0% / 96.3% / 100% | 3.59 |
| noisy | 30.4% / 94.4% / 100% | 58.9% / 96.3% / 100% | 3.19 |
| typos | 30.4% / 94.4% / 100% | 47.1% / 96.3% / 100% | 3.78 |
| colloquial | 29.6% / 90.7% / 96.3% | 43.2% / 91.4% / 100% | 3.93 |
| ru | 30.4% / 94.4% / 100% | 56.1% / 98.1% / 100% | 3.41 |
| **ALL** | **30.2% / 93.7% / 99.3%** | **50.9% / 95.7% / 100%** | **3.58** |

The gain is largest under `noisy` (+94% relative): the greeting and the story pull the dense ranking
toward unrelated chunks, and the cross-encoder, reading query and chunk together, ignores them. It is
smallest under `colloquial` (+46%), where even the cross-encoder is less sure and the relative cut keeps
more candidates.

Statistical check (cluster bootstrap over the 27 questions, 5 000 resamples, 95% CI):

| Metric | dense top-5 | rerank | relative change, 95% CI |
|---|---|---|---|
| **M3 context precision** | 30.2% [24.9, 36.1] | **50.9%** [42.9, 59.6] | **+68.3%**, CI [+45.8%, +96.8%] |
| M3, held-out half only (13 questions) | 27.7% | 43.5% | +57.1%, CI [+30.5%, +95.1%] |
| M3, tune half (14 questions) | 32.6% | 57.7% | +77.1%, CI [+42.4%, +122.0%] |
| context recall (guardrail) | 93.7% | 95.7% | +2.1%, CI [−0.8%, +6.4%] |
| context hit (guardrail) | 99.3% | 100% | +0.7%, CI [0.0%, +2.3%] |
| hit@1 | 89.6% | 94.1% | +5.0%, CI [−3.8%, +16.4%] |
| MRR | 0.938 | 0.963 | +2.7%, CI [−2.7%, +9.6%] |

The target is reached: precision is up **+68% relative** (30.2% → 50.9%). The lower bound of the 95%
CI (+45.8%) is well above +30%. The gain also holds on the held-out half, which played no part in
choosing the parameters (+57%, lower bound +30.5%). The guardrails
did not drop, they improved: the answer is now in the context in **every** case, and recall is higher
than with five dense chunks.

The improvement is qualitative, not just a smaller k. The re-ranker uses the 10 dense candidates, so it
can bring in a chunk that dense top-5 missed:

* `q23` colloquial ("if the purifier cartridge or the robot's dust filter wears out, do you swap it for
  free?"): dense top-5 had no gold chunk; the re-ranker puts *Warranty › What is not covered* **first**.
  This was the only retrieval miss of the baseline, and the cause of the weak "inference from indirect
  facts" answer in iteration 1.
* `q27` typos ("where is the sreial number"): the gold chunk moves from rank 4 to rank 1 (score 0.96 vs
  0.19 for the next).
* `q08` clean ("coffee machine shows C4"): 2 chunks sent instead of 5: the C4 row (0.93) and the FAQ
  about the water tank (0.62). Three unrelated error-code rows are no longer paid for.
* `q01` noisy: the E06 row (0.93) and the firmware note that fixed false E06 alarms (0.34) are both gold
  and now ranks 1–2. Dense ranked four other error-code rows above the firmware note.

### 5.5 Prompt v3 (guardrail fix from iteration 2)

`SYSTEM_PROMPT_V3` keeps the grounded-reasoning rule of v2 and adds two rules. First, **missing
information is not a fact**: if the documents do not mention a product, feature, service, price, date
or policy, the assistant says it has no information and must not conclude that it does not exist or is
not offered. Second, the product list in the system prompt is explicitly *not a complete catalogue*
(the model had used it as one to answer "no, Orbitra does not sell dishwashers"). The end-to-end run
checks this fix and the reranker together.

### 5.6 Cost of the technique

* **Latency.** The cross-encoder (568M parameters) on this laptop's CPU takes about **4 s for 10
  candidates** (7 s for 20), measured outside the cache. That is too slow for the ≤ 5 s target when
  added to the LLM call. Production options, from cheapest: run the reranker on a GPU (tens of ms), use
  a smaller multilingual cross-encoder, or export it to ONNX with int8 quantisation. The end-to-end
  latency in the run reports *excludes* this time because the reranker scores come from the cache.
* **Tokens.** Fewer chunks reduce prompt tokens on answerable questions (3.6 instead of 5 chunks
  sent).
* **Out-of-scope questions.** For questions outside the KB all reranker scores are low (≤ 0.3, often
  0.000), so the relative cut keeps all 5 chunks. A low *absolute* best score is a strong "no relevant
  documents" signal that could later be used to answer such questions without calling the LLM. It is
  not used yet.
* No extra LLM calls and no API quota.

### 5.7 End-to-end check (run `iter3-rerank`, all 150 cases)

The run was completed with a third API project after the second one hit the daily quota. 58 cases came
from the cache; the configuration was identical. All 150 answers were generated by the primary model
`gemini-3.1-flash-lite` (no fallbacks this time).

| Metric (all 150 cases) | baseline | iter1 (v2, dense top-5) | iter2-topk3 (rejected) | **iter3 (v3, rerank)** |
|---|---|---|---|---|
| M2 answer pass rate | 96.7% | 100% | 98.0% | **100%** |
| mean correctness (0–5) | 4.83 | 4.93 | 4.85 | **4.93** |
| faithfulness | 100% | 100% | 98.0% | **100%** |
| out-of-scope refusal | 100% | 100% | 86.7% | **100%** |
| false refusal | 3.7% | 0.0% | 0.7% | **0.0%** |
| context hit (answerable) | 99.3% | 99.3% | 98.5% | **100%** |
| **M3 context precision** | 30.2% | 30.2% | 48.9% | **50.9%** |
| chunks sent (answerable) | 5 | 5 | 3 | 3.58 |
| tokens / answer, answerable questions | 1 033 | 1 196 | 933 | **1 065** (−11% vs iter1) |
| tokens / answer, out-of-scope questions | 930 | 1 077 | 813 | 1 204 |

All guardrails hold, and every condition has a pass rate of 100%. Manual review:

* **Prompt v3 fixed the negative-inference risk.** "Does Orbitra sell a dishwasher?" (noisy, ru):
  "I have no information about dishwashers in the Orbitra documentation… please contact Orbitra support".
  15 of 15 out-of-scope cases were refused correctly.
* **`q23` colloquial is now answered for the right reason.** It cites *Warranty › What is not
  covered* ("filters are consumables and wear parts, not covered") instead of iteration 1's inference
  from "filters are sold in the store".
* `q27` typos: the serial-number location is now in the context (rank 1) and answered correctly.
* Two cases scored 4 instead of 5 (`q09` clean, `q21` colloquial; both still pass): minor omissions in
  otherwise correct answers, within the judge's normal variation.

Tokens: on answerable questions the context of 3.6 instead of 5 chunks saves about 11% compared with
iteration 1, even though the v3 system prompt is longer. On out-of-scope questions the relative cut keeps
all 5 chunks (§5.6), and with the longer prompt they cost more. A possible next step is to cut on a low
*absolute* best score for those questions. The latency numbers of this run (p50 2.1 s) do not include the
reranker (cached; about 4 s on the laptop CPU, §5.6) and are dominated by the provider, as in every run.

### 5.8 Milestone conclusions of iteration 3

* **Target reached.** M3 context precision went from 30.2% to 50.9% (**+68%**, 95% CI +46…+97%;
  +57% on held-out questions), at equal-or-better recall and with all end-to-end guardrails at 100%.
* The gain is qualitative. A cross-encoder that reads query and chunk together replaces "always the 5
  nearest vectors" with "the chunks that actually answer the question". It fixed the only retrieval
  miss of the baseline, and it is strongest exactly where the bi-encoder was weakest (`noisy`: +94%).
* The price is reranker latency on CPU. That is an infrastructure question (GPU, smaller model,
  quantisation), not a quality one.
* **Iteration 3 is accepted** as the final configuration: dense top-10 → `bge-reranker-v2-m3` →
  relative cut-off 0.02 (1–5 chunks) → prompt v3.
* In the Streamlit UI, prompt v3 is the default. Re-ranking is an opt-in sidebar toggle ("Re-rank with
  cross-encoder") because of its CPU latency and its ~2 GB of optional dependencies.

---

## Part 6. Final summary

| | baseline (module 03) | final (iteration 3) |
|---|---|---|
| Retrieval | dense, fixed top-5 | dense top-10 → cross-encoder re-rank → adaptive 1–5 chunks |
| Generation prompt | v1 ("never guess") | v3 (grounded reasoning, no conclusions from missing info) |
| **M3 context precision** (target) | 30.2% | **50.9% (+68%)** |
| M1 context hit | 99.3% | 100% |
| context recall | 93.7% | 95.7% |
| hit@1 / MRR | 89.6% / 0.938 | 94.1% / 0.963 |
| **M2 answer pass rate** | 96.7% | **100%** |
| false refusal | 3.7% | 0% |
| faithfulness / out-of-scope refusal | 100% / 100% | 100% / 100% |
| tokens / answer (answerable) | 1 033 | 1 065 |
| LLM calls / answer | 1 | 1 |

**What was learned**

1. **The value of a metric depends on headroom, not only on importance.** Hit@5 and pass rate were the
   right business metrics, but the baseline already met them. The useful finding of the baseline was
   *where* the system still loses: in generation (false refusals) and in context quality (70% of what
   the LLM reads is irrelevant).
2. **Textbook techniques must be measured, not assumed.** Hybrid BM25 and query rewriting are standard
   advanced-RAG recommendations. On a small, well-annotated KB with a strong multilingual embedding
   model and multilingual users, they made retrieval worse or cost more than they gave. The automated
   harness rejected them in minutes, mostly from cache.
3. **Guardrails catch side effects that the target metric does not.** The iteration-2 top-3 experiment
   looked like a win on tokens and precision, and only the out-of-scope refusal rate revealed a
   hallucination risk. That led to prompt v3.
4. **Precision without recall is easy, precision with recall needs a better relevance model.** A
   smaller k raised precision but lost answers. The cross-encoder raised precision *and* recall.

**Recommendations**

* Production: run the reranker on a GPU or a quantised/smaller model to keep the reranker under ~200 ms.
  Use the low absolute reranker score as an early "no relevant documents" signal for out-of-scope
  questions (fewer tokens, possible answer without an LLM call).
* Availability: the free-tier provider caused most of the latency (p95 15–20 s from time-outs and
  fallbacks) and limited the experiments (500 requests/model/day). A paid tier or shorter time-outs with
  earlier fallback are the cheapest latency improvement.
* Evaluation: extend the golden set with real customer questions (especially colloquial and non-English
  ones, the hardest conditions), and add a second judge model or periodic human review to control
  judge bias.
* Query rewriting (iteration 2, kept in the code) is the first candidate if real traffic is noisier than
  this dataset.
