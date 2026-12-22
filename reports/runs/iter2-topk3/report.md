# Evaluation run `iter2-topk3`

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
  "top_k": 3,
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
| clean | 27 | 88.9% | 100.0% | 100.0% | 94.4% | 0.938 | 3.00 | 50.6% | 94.4% |
| noisy | 27 | 81.5% | 100.0% | 100.0% | 91.4% | 0.901 | 3.00 | 48.1% | 91.4% |
| typos | 27 | 96.3% | 96.3% | 96.3% | 90.7% | 0.963 | 3.00 | 49.4% | 90.7% |
| colloquial | 27 | 88.9% | 96.3% | 96.3% | 86.4% | 0.920 | 3.00 | 45.7% | 86.4% |
| ru | 27 | 92.6% | 100.0% | 100.0% | 94.4% | 0.957 | 3.00 | 50.6% | 94.4% |
| **ALL** | 135 | 89.6% | 98.5% | 98.5% | 91.5% | 0.936 | 3.00 | 48.9% | 91.5% |

**With product filter**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 100.0% | 100.0% | 94.4% | 0.938 | 3.00 | 50.6% | 94.4% |
| noisy | 27 | 81.5% | 100.0% | 100.0% | 91.4% | 0.901 | 3.00 | 48.1% | 91.4% |
| typos | 27 | 96.3% | 96.3% | 96.3% | 90.7% | 0.963 | 3.00 | 49.4% | 90.7% |
| colloquial | 27 | 88.9% | 96.3% | 96.3% | 86.4% | 0.920 | 3.00 | 45.7% | 86.4% |
| ru | 27 | 92.6% | 100.0% | 100.0% | 94.4% | 0.957 | 3.00 | 50.6% | 94.4% |
| **ALL** | 135 | 89.6% | 98.5% | 98.5% | 91.5% | 0.936 | 3.00 | 48.9% | 91.5% |

## End-to-end answer quality (LLM judge, no product filter, top-3)

| Condition | n | pass rate | correctness (0-5) | faithfulness | OOS refusal | false refusal | context hit@5 | latency p50 / p95, s | tokens | LLM calls | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 30 | 100.0% | 4.97 | 100.0% | 100.0% | 0.0% | 100.0% | 1.16 / 13.90 | 885 | 1.0 | 0 |
| noisy | 30 | 96.7% | 4.80 | 96.7% | 66.7% | 0.0% | 100.0% | 1.25 / 18.17 | 948 | 1.1 | 0 |
| typos | 30 | 96.7% | 4.80 | 96.7% | 100.0% | 3.7% | 96.3% | 1.08 / 13.26 | 883 | 1.1 | 0 |
| colloquial | 30 | 100.0% | 4.90 | 100.0% | 100.0% | 0.0% | 96.3% | 1.89 / 29.58 | 930 | 1.1 | 0 |
| ru | 30 | 96.7% | 4.80 | 96.7% | 66.7% | 0.0% | 100.0% | 1.38 / 17.05 | 959 | 1.2 | 0 |
| **ALL** | 150 | 98.0% | 4.85 | 98.0% | 86.7% | 0.7% | 98.5% | 1.28 / 18.73 | 921 | 1.1 | 0 |

## Failed end-to-end cases (3)

| Case | Score | Context hit | Query | Judge reason |
|---|---|---|---|---|
| q27:typos | 0 | **no** | where is the sreial number on the robovac r7 | The assistant refused to answer even though the reference answer provided the necessary information, though it is noted that the provided context documents did not actually contain the location of the serial number. |
| q28:noisy | 1 | — | Good morning! I bought a couple of things in your shop last month and I'm mostly happy, but does Orbitra sell a dishwasher? I would really appreciate your help, have a great day. | The assistant hallucinated a list of products that are not mentioned in the provided context documents. |
| q28:ru | 1 | — | Продаёт ли Orbitra посудомоечную машину? | The assistant hallucinated a list of products that were not present in the provided context documents. |
