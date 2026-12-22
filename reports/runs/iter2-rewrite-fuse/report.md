# Evaluation run `iter2-rewrite-fuse`

*Generated 2026-12-22 20:22 by `scripts/run_eval.py`.*

## Configuration

```json
{
  "pipeline": "rewrite-fuse",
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
    "mode": "fuse"
  },
  "system_prompt_sha": "6315f7ba2435"
}
```

## Retrieval (chunk-level, answerable questions)

**No product filter (default UI)**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 96.3% | 100.0% | 96.3% | 0.935 | 5.00 | 31.1% | 96.3% |
| noisy | 27 | 85.2% | 100.0% | 100.0% | 96.3% | 0.920 | 5.00 | 31.1% | 96.3% |
| typos | 27 | 96.3% | 96.3% | 100.0% | 96.3% | 0.970 | 5.00 | 31.1% | 96.3% |
| colloquial | 27 | 85.2% | 96.3% | 96.3% | 90.7% | 0.907 | 5.00 | 29.6% | 90.7% |
| ru | 27 | 92.6% | 96.3% | 100.0% | 96.3% | 0.954 | 5.00 | 31.1% | 96.3% |
| **ALL** | 135 | 89.6% | 97.0% | 99.3% | 95.2% | 0.937 | 5.00 | 30.8% | 95.2% |

**With product filter**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 96.3% | 100.0% | 96.3% | 0.935 | 5.00 | 31.1% | 96.3% |
| noisy | 27 | 85.2% | 100.0% | 100.0% | 96.3% | 0.920 | 5.00 | 31.1% | 96.3% |
| typos | 27 | 96.3% | 96.3% | 100.0% | 96.3% | 0.970 | 5.00 | 31.1% | 96.3% |
| colloquial | 27 | 85.2% | 96.3% | 96.3% | 90.7% | 0.907 | 5.00 | 29.6% | 90.7% |
| ru | 27 | 92.6% | 96.3% | 100.0% | 96.3% | 0.954 | 5.00 | 31.1% | 96.3% |
| **ALL** | 135 | 89.6% | 97.0% | 99.3% | 95.2% | 0.937 | 5.00 | 30.8% | 95.2% |
