# Evaluation run `iter2-hybrid-bm25`

*Generated 2026-12-22 20:22 by `scripts/run_eval.py`.*

## Configuration

```json
{
  "pipeline": "hybrid-bm25",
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
    "retriever": "hybrid",
    "candidates": 30,
    "rrf_k": 10,
    "bm25_weight": 0.3
  },
  "system_prompt_sha": "6315f7ba2435"
}
```

## Retrieval (chunk-level, answerable questions)

**No product filter (default UI)**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 100.0% | 100.0% | 96.3% | 0.944 | 5.00 | 31.1% | 96.3% |
| noisy | 27 | 85.2% | 100.0% | 100.0% | 96.3% | 0.920 | 5.00 | 31.1% | 96.3% |
| typos | 27 | 92.6% | 100.0% | 100.0% | 96.3% | 0.951 | 5.00 | 31.1% | 96.3% |
| colloquial | 27 | 70.4% | 96.3% | 96.3% | 89.5% | 0.827 | 5.00 | 28.9% | 89.5% |
| ru | 27 | 85.2% | 96.3% | 96.3% | 92.6% | 0.901 | 5.00 | 30.4% | 92.6% |
| **ALL** | 135 | 84.4% | 98.5% | 98.5% | 94.2% | 0.909 | 5.00 | 30.5% | 94.2% |

**With product filter**

| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |
|---|---|---|---|---|---|---|---|---|---|
| clean | 27 | 88.9% | 100.0% | 100.0% | 96.3% | 0.944 | 5.00 | 31.1% | 96.3% |
| noisy | 27 | 85.2% | 100.0% | 100.0% | 96.3% | 0.920 | 5.00 | 31.1% | 96.3% |
| typos | 27 | 92.6% | 100.0% | 100.0% | 96.3% | 0.957 | 5.00 | 31.1% | 96.3% |
| colloquial | 27 | 74.1% | 96.3% | 96.3% | 88.3% | 0.833 | 5.00 | 28.1% | 88.3% |
| ru | 27 | 85.2% | 96.3% | 96.3% | 92.6% | 0.901 | 5.00 | 30.4% | 92.6% |
| **ALL** | 135 | 85.2% | 98.5% | 98.5% | 94.0% | 0.911 | 5.00 | 30.4% | 94.0% |
