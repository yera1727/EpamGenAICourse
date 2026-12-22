"""Evaluation runner: executes the golden cases against a pipeline and aggregates the metrics.

Two stages:
    retrieval - every case (question x condition) x filter mode {none, product}; chunk-level metrics
    e2e       - every case through the full pipeline (no product filter, as in the default UI),
                answer judged by an LLM; latency, tokens and LLM calls are recorded
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

from ..rag import format_context
from .dataset import EvalCase
from .judge import judge_answer
from .metrics import KS, PASS_SCORE, mean, percentile, retrieval_metrics

logger = logging.getLogger(__name__)

FILTER_MODES = ("none", "product")


@dataclass
class StageResult:
    records: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- retrieval


def run_retrieval(pipeline, cases: list[EvalCase], top_k: int = max(KS)) -> StageResult:
    records = []
    for n, case in enumerate(cases, start=1):
        q = case.question
        for mode in FILTER_MODES:
            product = q.product_id if mode == "product" and q.product_id != "all" else None
            hits, _ = pipeline.retrieve(case.query, product_id=product, top_k=top_k)
            ids = [h.payload.get("chunk_id", h.id) for h in hits]
            rec = {
                "case_id": case.case_id,
                "qid": q.id,
                "condition": case.condition,
                "filter": mode,
                "answerable": q.answerable,
                "query": case.query,
                "retrieved": ids,
                "scores": [round(h.score, 4) for h in hits],
            }
            if getattr(pipeline, "last_rewrite", ""):
                rec["rewritten_query"] = pipeline.last_rewrite
            if q.answerable:
                rec.update(retrieval_metrics(ids, q.expected_chunks))
            records.append(rec)
        if n % 25 == 0:
            logger.info("retrieval: %d/%d cases", n, len(cases))
    return StageResult(records, summarize_retrieval(records))


def summarize_retrieval(records: list[dict]) -> dict:
    out: dict = {}
    for mode in FILTER_MODES:
        rows = [r for r in records if r["filter"] == mode and r["answerable"]]
        if not rows:
            continue
        groups = defaultdict(list)
        for r in rows:
            groups[r["condition"]].append(r)
        groups["ALL"] = rows
        out[mode] = {
            cond: {
                "n": len(rs),
                **{f"hit@{k}": mean(r[f"hit@{k}"] for r in rs) for k in KS},
                f"recall@{max(KS)}": mean(r[f"recall@{max(KS)}"] for r in rs),
                "mrr": mean(r["rr"] for r in rs),
                "ctx_precision": mean(r["ctx_precision"] for r in rs),
                "ctx_recall": mean(r["ctx_recall"] for r in rs),
                "ctx_hit": mean(r["ctx_hit"] for r in rs),
                "ctx_n": mean(r["ctx_n"] for r in rs),
            }
            for cond, rs in groups.items()
        }
    return out


# ---------------------------------------------------------------------------- end-to-end


def run_e2e(pipeline, judge_llm, cases: list[EvalCase], top_k: int = 5) -> StageResult:
    records = []
    for n, case in enumerate(cases, start=1):
        q = case.question
        rec: dict = {
            "case_id": case.case_id,
            "qid": q.id,
            "condition": case.condition,
            "answerable": q.answerable,
            "query": case.query,
        }
        calls_before = pipeline.llm.api_calls + pipeline.llm.cache_hits
        try:
            result = pipeline.answer(case.query, top_k=top_k)
        except Exception as exc:  # keep going: a failed case is a measurement too
            logger.warning("%s: pipeline failed: %s", case.case_id, exc)
            rec.update(error=f"pipeline: {exc}", correctness=0, passed=False)
            records.append(rec)
            continue
        ids = [h.payload.get("chunk_id", h.id) for h in result.hits]
        rec.update(
            answer=result.answer,
            model=result.model,
            retrieved=ids,
            timings={k: round(v, 3) for k, v in result.timings.items()},
            latency_s=round(sum(result.timings.values()), 3),
            # answer tokens + tokens of auxiliary LLM calls (query rewriting)
            tokens=result.usage.get("total_tokens", 0) + getattr(pipeline, "last_rewrite_tokens", 0),
            llm_calls=pipeline.llm.api_calls + pipeline.llm.cache_hits - calls_before,
        )
        if getattr(pipeline, "last_rewrite", ""):
            rec["rewritten_query"] = pipeline.last_rewrite
        rec["ctx_n"] = len(ids)
        if q.answerable:
            rec["context_hit"] = bool(set(ids) & set(q.expected_chunks))
            rec["ctx_precision"] = len(set(ids) & set(q.expected_chunks)) / len(ids) if ids else 0.0
        try:
            verdict = judge_answer(judge_llm, q.question, q.expected_answer, format_context(result.hits), result.answer)
            rec.update(verdict, passed=verdict["correctness"] >= PASS_SCORE)
        except Exception as exc:
            logger.warning("%s: judge failed: %s", case.case_id, exc)
            rec.update(error=f"judge: {exc}", correctness=0, passed=False)
        records.append(rec)
        logger.info("e2e %d/%d %s -> %s", n, len(cases), case.case_id, rec.get("correctness"))
    return StageResult(records, summarize_e2e(records))


def summarize_e2e(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[r["condition"]].append(r)
    groups["ALL"] = records
    out = {}
    for cond, rs in groups.items():
        ok = [r for r in rs if "error" not in r]
        ans = [r for r in ok if r["answerable"]]
        oos = [r for r in ok if not r["answerable"]]
        # Quality metrics are computed over cases that produced an answer and a verdict;
        # provider failures are reported separately as the error rate (availability).
        out[cond] = {
            "n": len(rs),
            "errors": len(rs) - len(ok),
            "error_rate": (len(rs) - len(ok)) / len(rs) if rs else float("nan"),
            "pass_rate": mean(r["passed"] for r in ok),
            "correctness": mean(r["correctness"] for r in ok),
            "pass_rate_answerable": mean(r["passed"] for r in ans),
            "faithfulness": mean(r["faithful"] for r in ok),
            "oos_refusal": mean(r["refused"] for r in oos),
            "false_refusal": mean(r["refused"] for r in ans),
            "context_hit@5": mean(r["context_hit"] for r in ans),
            "ctx_precision": mean(r["ctx_precision"] for r in ans if "ctx_precision" in r),
            "ctx_n": mean(r["ctx_n"] for r in ok if "ctx_n" in r),
            "latency_p50": percentile([r["latency_s"] for r in ok], 50),
            "latency_p95": percentile([r["latency_s"] for r in ok], 95),
            "tokens_avg": mean(r["tokens"] for r in ok),
            "llm_calls_avg": mean(r["llm_calls"] for r in ok),
        }
    return out

