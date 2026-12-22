# Evaluation run `iter3-rerank`

*Generated 2026-12-22 21:59 by `scripts/run_eval.py`.*

## Configuration

```json
{
  "pipeline": "rerank",
  "conditions": [
    "clean",
    "noisy",
    "typos",
    "colloquial",
    "ru"
  ],
  "questions": "all",
  "cases": 150,
  "top_k": 5,
  "embedding_model": "gemini-embedding-001",
  "chat_models": [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash"
  ],
  "judge_models": [
    "gemini-3.1-flash-lite"
  ],
  "pipeline_options": {
    "system_prompt": "v3",
    "retriever": "rerank",
    "candidates": 10,
    "threshold": 0.0,
    "relative": 0.02,
    "min_k": 1,
    "max_k": 5
  },
  "system_prompt_sha": "102f4f1f948e"
}
```

## Retrieval (chunk-level, answerable questions)

**No product filter (default UI)**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 100.0% | 100.0% | 100.0% | 96.3% | 1.000 | 3.59 | 49.0% | 96.3% |
| noisy | 27 | 100.0% | 100.0% | 100.0% | 96.3% | 1.000 | 3.19 | 58.9% | 96.3% |
| typos | 27 | 92.6% | 100.0% | 100.0% | 96.3% | 0.963 | 3.78 | 47.1% | 96.3% |
| colloquial | 27 | 81.5% | 88.9% | 100.0% | 91.4% | 0.878 | 3.93 | 43.2% | 91.4% |
| ru | 27 | 96.3% | 100.0% | 100.0% | 98.1% | 0.975 | 3.41 | 56.1% | 98.1% |
| **ALL** | 135 | 94.1% | 97.8% | 100.0% | 95.7% | 0.963 | 3.58 | 50.9% | 95.7% |

**With product filter**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 100.0% | 100.0% | 100.0% | 96.3% | 1.000 | 3.59 | 49.0% | 96.3% |
| noisy | 27 | 100.0% | 100.0% | 100.0% | 96.3% | 1.000 | 3.26 | 58.0% | 96.3% |
| typos | 27 | 92.6% | 100.0% | 100.0% | 96.3% | 0.963 | 3.78 | 47.1% | 96.3% |
| colloquial | 27 | 81.5% | 88.9% | 100.0% | 91.4% | 0.878 | 3.89 | 43.4% | 91.4% |
| ru | 27 | 96.3% | 100.0% | 100.0% | 98.1% | 0.975 | 3.37 | 56.4% | 98.1% |
| **ALL** | 135 | 94.1% | 97.8% | 100.0% | 95.7% | 0.963 | 3.58 | 50.8% | 95.7% |

## End-to-end answer quality (LLM judge, no product filter, top-5)

| Condition | n | pass rate | correctness (0-5) | faithfulness | OOS refusal | false refusal | context hit@5 | latency p50 / p95, s | tokens | LLM calls | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 30 | 100.0% | 4.90 | 100.0% | 100.0% | 0.0% | 100.0% | 1.66 / 15.86 | 1053 | 1.0 | 0 |
| noisy | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 1.97 / 15.60 | 1063 | 1.0 | 0 |
| typos | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 1.36 / 32.92 | 1087 | 1.0 | 0 |
| colloquial | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 2.27 / 13.43 | 1119 | 1.0 | 0 |
| ru | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 2.65 / 10.01 | 1073 | 1.1 | 0 |
| **ALL** | 150 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 2.09 / 15.86 | 1079 | 1.0 | 0 |

## Failed end-to-end cases (0)

