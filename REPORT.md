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
