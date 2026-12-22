"""Metric functions. Pure Python, no API calls - covered by unit tests."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

KS = (1, 3, 5)
PASS_SCORE = 4  # judge score >= 4 ("acceptable" on the SME 0..5 scale) counts as a passed answer


def retrieval_metrics(retrieved: Sequence[str], gold: Iterable[str], ks: Sequence[int] = KS) -> dict[str, float]:
    """Chunk-level retrieval metrics for one query.

    hit@k     - at least one gold chunk is in the top-k (the answer is in the LLM context)
    recall@k  - share of gold chunks found in the top-k (context recall)
    rr        - reciprocal rank of the first gold chunk (0 if none was retrieved)
    """
    gold_set = set(gold)
    if not gold_set:
        raise ValueError("retrieval metrics need at least one gold chunk")
    first = next((i + 1 for i, cid in enumerate(retrieved) if cid in gold_set), None)
    result: dict[str, float] = {"rr": 1.0 / first if first else 0.0, "rank": float(first or 0)}
    for k in ks:
        top = set(retrieved[:k])
        result[f"hit@{k}"] = float(bool(top & gold_set))
        result[f"recall@{k}"] = len(top & gold_set) / len(gold_set)
    return result


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def percentile(values: Iterable[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100)."""
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]
