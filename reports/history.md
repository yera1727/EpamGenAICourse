# Evaluation history

Headline metrics of every evaluation run (all 5 query conditions; see `reports/runs/<run>/report.md`).

| Run | M1 context hit@5 | MRR@5 | M2 answer pass rate | mean correctness | faithfulness | OOS refusal | latency p50 | latency p95 | tokens/answer | LLM calls/answer | error rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 99.3% | 0.94 | 96.7% | 4.83 | 100.0% | 100.0% | 0.79 s | 15.10 s | 1023 | 1.00 | 0.0% |
| `iter1-prompt-v2` | 99.3% | 0.94 | 100.0% | 4.93 | 100.0% | 100.0% | 1.15 s | 20.10 s | 1185 | 1.07 | 0.0% |
