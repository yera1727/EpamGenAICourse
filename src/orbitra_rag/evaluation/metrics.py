"""Metric functions. Pure Python, no API calls - covered by unit tests."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence

KS = (1, 3, 5)
PASS_SCORE = 4  # judge score >= 4 ("acceptable" on the SME 0..5 scale) counts as a passed answer


def retrieval_metrics(retrieved: Sequence[str], gold: Iterable[str], ks: Sequence[int] = KS) -> dict[str, float]:
    """Chunk-level retrieval metrics for one query.

    hit@k     - at least one gold chunk is in the top-k (the answer is in the LLM context)
    recall@k  - share of gold chunks found in the top-k (context recall)
    rr        - reciprocal rank of the first gold chunk (0 if none was retrieved)
    The *sent context* is the whole `retrieved` list (fixed top-k, or a variable number of chunks
    after an adaptive cut-off):
    ctx_precision - share of the sent chunks that are gold chunks (context precision)
    ctx_recall    - share of the gold chunks that were sent
    ctx_hit       - at least one gold chunk was sent
    ctx_n         - number of chunks sent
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
    sent = set(retrieved)
    result["ctx_n"] = float(len(retrieved))
    result["ctx_precision"] = len(sent & gold_set) / len(retrieved) if retrieved else 0.0
    result["ctx_recall"] = len(sent & gold_set) / len(gold_set)
    result["ctx_hit"] = float(bool(sent & gold_set))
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


def bootstrap_ci(
    groups: Sequence[Sequence[float]], stat: Callable[[list[float]], float] = mean, n: int = 2000, seed: int = 7, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI of `stat` over clusters (e.g. all cases of one question form a cluster,
    because the 5 variants of a question are not independent samples)."""
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        sample = [v for _ in groups for v in groups[rng.randrange(len(groups))]]
        stats.append(stat(sample))
    stats.sort()
    return stats[int(alpha / 2 * n)], stats[int((1 - alpha / 2) * n) - 1]


def paired_bootstrap_relative(
    base: dict[str, list[float]], new: dict[str, list[float]], n: int = 2000, seed: int = 7, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Relative change mean(new)/mean(base) - 1 with a paired cluster-bootstrap CI.
    `base` / `new`: cluster id (question) -> values of its cases, same keys and order in both."""
    keys = sorted(base)
    rng = random.Random(seed)

    def rel(sample_keys):
        b = mean([v for k in sample_keys for v in base[k]])
        m = mean([v for k in sample_keys for v in new[k]])
        return m / b - 1 if b else float("nan")

    point = rel(keys)
    stats = sorted(rel([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(n))
    return point, stats[int(alpha / 2 * n)], stats[int((1 - alpha / 2) * n) - 1]
