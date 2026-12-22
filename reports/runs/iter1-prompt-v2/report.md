# Evaluation run `iter1-prompt-v2`

*Generated 2026-12-22 20:22 by `scripts/run_eval.py`.*

## Configuration

```json
{
  "pipeline": "prompt-v2",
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
    "system_prompt": "v2"
  },
  "system_prompt_sha": "6315f7ba2435"
}
```

## Retrieval (chunk-level, answerable questions)

**No product filter (default UI)**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 100.0% | 100.0% | 94.4% | 0.938 | 5.00 | 30.4% | 94.4% |
| noisy | 27 | 81.5% | 100.0% | 100.0% | 94.4% | 0.901 | 5.00 | 30.4% | 94.4% |
| typos | 27 | 96.3% | 96.3% | 100.0% | 94.4% | 0.972 | 5.00 | 30.4% | 94.4% |
| colloquial | 27 | 88.9% | 96.3% | 96.3% | 90.7% | 0.920 | 5.00 | 29.6% | 90.7% |
| ru | 27 | 92.6% | 100.0% | 100.0% | 94.4% | 0.957 | 5.00 | 30.4% | 94.4% |
| **ALL** | 135 | 89.6% | 98.5% | 99.3% | 93.7% | 0.938 | 5.00 | 30.2% | 93.7% |

**With product filter**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 100.0% | 100.0% | 94.4% | 0.938 | 5.00 | 30.4% | 94.4% |
| noisy | 27 | 81.5% | 100.0% | 100.0% | 94.4% | 0.901 | 5.00 | 30.4% | 94.4% |
| typos | 27 | 96.3% | 96.3% | 100.0% | 94.4% | 0.972 | 5.00 | 30.4% | 94.4% |
| colloquial | 27 | 88.9% | 96.3% | 96.3% | 90.7% | 0.920 | 5.00 | 29.6% | 90.7% |
| ru | 27 | 92.6% | 100.0% | 100.0% | 94.4% | 0.957 | 5.00 | 30.4% | 94.4% |
| **ALL** | 135 | 89.6% | 98.5% | 99.3% | 93.7% | 0.938 | 5.00 | 30.2% | 93.7% |

## End-to-end answer quality (LLM judge, no product filter, top-5)

| Condition | n | pass rate | correctness (0-5) | faithfulness | OOS refusal | false refusal | context hit@5 | latency p50 / p95, s | tokens | LLM calls | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 0.92 / 9.89 | 1155 | 1.0 | 0 |
| noisy | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 1.18 / 8.66 | 1209 | 1.1 | 0 |
| typos | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 100.0% | 1.69 / 37.41 | 1179 | 1.1 | 0 |
| colloquial | 30 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 96.3% | 1.77 / 22.06 | 1182 | 1.0 | 0 |
| ru | 30 | 100.0% | 4.90 | 100.0% | 100.0% | 0.0% | 100.0% | 0.92 / 20.10 | 1197 | 1.1 | 0 |
| **ALL** | 150 | 100.0% | 4.93 | 100.0% | 100.0% | 0.0% | 99.3% | 1.15 / 20.10 | 1185 | 1.1 | 0 |

## Failed end-to-end cases (0)

