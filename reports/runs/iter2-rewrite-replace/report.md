# Evaluation run `iter2-rewrite-replace`

*Generated 2026-12-22 20:22 by `scripts/run_eval.py`.*

## Configuration

```json
{
  "pipeline": "rewrite-replace",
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
    "system_prompt": "v2",
    "retriever": "rewrite",
    "mode": "replace"
  },
  "system_prompt_sha": "6315f7ba2435"
}
```

## Retrieval (chunk-level, answerable questions)

**No product filter (default UI)**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 92.6% | 96.3% | 96.3% | 92.6% | 0.944 | 5.00 | 30.4% | 92.6% |
| noisy | 27 | 92.6% | 96.3% | 96.3% | 92.6% | 0.944 | 5.00 | 30.4% | 92.6% |
| typos | 27 | 92.6% | 96.3% | 96.3% | 92.6% | 0.944 | 5.00 | 30.4% | 92.6% |
| colloquial | 27 | 92.6% | 92.6% | 96.3% | 89.5% | 0.935 | 5.00 | 28.9% | 89.5% |
| ru | 27 | 96.3% | 96.3% | 96.3% | 92.6% | 0.963 | 5.00 | 30.4% | 92.6% |
| **ALL** | 135 | 93.3% | 95.6% | 96.3% | 92.0% | 0.946 | 5.00 | 30.1% | 92.0% |

**With product filter**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 92.6% | 96.3% | 96.3% | 92.6% | 0.944 | 5.00 | 30.4% | 92.6% |
| noisy | 27 | 92.6% | 96.3% | 96.3% | 92.6% | 0.944 | 5.00 | 30.4% | 92.6% |
| typos | 27 | 92.6% | 96.3% | 96.3% | 92.6% | 0.944 | 5.00 | 30.4% | 92.6% |
| colloquial | 27 | 92.6% | 92.6% | 96.3% | 89.5% | 0.935 | 5.00 | 28.9% | 89.5% |
| ru | 27 | 96.3% | 96.3% | 96.3% | 92.6% | 0.963 | 5.00 | 30.4% | 92.6% |
| **ALL** | 135 | 93.3% | 95.6% | 96.3% | 92.0% | 0.946 | 5.00 | 30.1% | 92.0% |
