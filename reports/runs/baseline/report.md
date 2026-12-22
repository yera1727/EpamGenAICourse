# Evaluation run `baseline`

*Generated 2026-12-22 20:22 by `scripts/run_eval.py`.*

## Configuration

```json
{
  "pipeline": "baseline",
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
    "system_prompt": "v1"
  },
  "system_prompt_sha": "f481dcc69cdd"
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
| clean | 30 | 96.7% | 4.83 | 100.0% | 100.0% | 3.7% | 100.0% | 0.80 / 17.80 | 976 | 1.0 | 0 |
| noisy | 30 | 96.7% | 4.83 | 100.0% | 100.0% | 3.7% | 100.0% | 0.76 / 14.41 | 1049 | 1.0 | 0 |
| typos | 30 | 96.7% | 4.87 | 100.0% | 100.0% | 3.7% | 100.0% | 0.76 / 21.41 | 999 | 1.0 | 0 |
| colloquial | 30 | 93.3% | 4.73 | 100.0% | 100.0% | 7.4% | 96.3% | 0.78 / 15.10 | 1054 | 1.0 | 0 |
| ru | 30 | 100.0% | 4.90 | 100.0% | 100.0% | 0.0% | 100.0% | 0.79 / 6.04 | 1035 | 1.0 | 0 |
| **ALL** | 150 | 96.7% | 4.83 | 100.0% | 100.0% | 3.7% | 99.3% | 0.79 / 15.10 | 1023 | 1.0 | 0 |

## Failed end-to-end cases (5)

| Case | Score | Context hit | Query | Judge reason |
|---|---|---|---|---|
| q15:clean | 3 | yes | Is the AirPure A5 enough for a 60 m² living room? | The assistant correctly identifies the room size limit but unnecessarily refuses to conclude that 60 m² exceeds the recommendation, which is a logical deduction supported by the context. |
| q15:noisy | 3 | yes | Hello support team, I have been a loyal customer for years and recommended you to my friends. is the AirPure A5 enough for a 60 m² living room? Many thanks and best regards from a tired customer. | The assistant correctly identified the room size limit but failed to conclude that 60 m² exceeds the recommendation, instead incorrectly claiming it lacked information to answer. |
| q15:typos | 3 | yes | is the aairpure a5 enough for a 60 m² ilving room | The assistant correctly identified the room size limit but unnecessarily refused to draw the logical conclusion that 60 m² exceeds the recommendation. |
| q15:colloquial | 3 | yes | Will one AirPure handle my big open-plan lounge of roughly 60 square metres? | The assistant correctly identified the room size limit but unnecessarily refused to draw the logical conclusion that 60 m² exceeds the recommendation. |
| q23:colloquial | 0 | **no** | If the purifier cartridge or the robot's dust filter wears out, do you swap it for free? | The assistant incorrectly claimed it lacked information when the policy on consumables is implicitly covered by the provided documentation. |
