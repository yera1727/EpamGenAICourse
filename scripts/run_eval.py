"""Automated evaluation of the RAG system under a range of operational conditions.

Runs the golden questions (data/eval) in 5 query conditions (clean, noisy, typos, colloquial, ru),
measures retrieval (with and without product filter) and end-to-end answer quality (LLM judge),
and writes reports/runs/<run>/report.md + reports/history.md.

Embeddings and LLM calls are cached in .cache/eval, so re-running an unchanged configuration is
free and only what a change affects is recomputed.

Usage:
    python scripts/run_eval.py --run baseline                          # everything
    python scripts/run_eval.py --run baseline --stage retrieval        # retrieval only (cheap)
    python scripts/run_eval.py --run test --conditions clean --questions q01,q08 --stage e2e
    python scripts/run_eval.py --run baseline --rpm 10                 # throttle LLM calls (free tier)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time

from tenacity import wait_exponential

from orbitra_rag import rag
from orbitra_rag.config import get_settings
from orbitra_rag.embeddings import EmbeddingsClient
from orbitra_rag.evaluation.cache import CachedEmbeddings, CachedLLM
from orbitra_rag.evaluation.dataset import CONDITIONS, build_cases
from orbitra_rag.evaluation.report import headline, write_run
from orbitra_rag.evaluation.runner import run_e2e, run_retrieval
from orbitra_rag.hybrid import HybridRAGPipeline
from orbitra_rag.llm import LLMClient
from orbitra_rag.providers import ConfigurationError
from orbitra_rag.query_rewrite import QueryRewritePipeline
from orbitra_rag.vector_store import VectorStore

# name -> pipeline options; every evaluated variant stays reproducible
PIPELINES = {
    "baseline": {"system_prompt": "v1"},
    "prompt-v2": {"system_prompt": "v2"},
    # iteration 2 candidates (generation = prompt v2)
    "hybrid-bm25": {"system_prompt": "v2", "retriever": "hybrid", "candidates": 30, "rrf_k": 10, "bm25_weight": 0.3},
    "rewrite-replace": {"system_prompt": "v2", "retriever": "rewrite", "mode": "replace"},
    "rewrite-fuse": {"system_prompt": "v2", "retriever": "rewrite", "mode": "fuse"},
    # iteration 3: prompt v3 + cross-encoder re-ranking with adaptive context size
    "prompt-v3": {"system_prompt": "v3"},
    "rerank": {"system_prompt": "v3", "retriever": "rerank", "candidates": 10, "threshold": 0.0, "relative": 0.02, "min_k": 1, "max_k": 5},
}


def patient(llm: LLMClient) -> LLMClient:
    """Batch evaluation can wait: retry longer on 429/503 before falling back to another model."""
    llm.wait = wait_exponential(multiplier=2, min=4, max=60)
    return llm


def build_pipeline(name: str, embedder, llm, top_k: int):
    opts = dict(PIPELINES[name])
    common = dict(
        embedder=embedder, store=VectorStore(), llm=llm, top_k=top_k, system_prompt=rag.SYSTEM_PROMPTS[opts.pop("system_prompt")]
    )
    retriever = opts.pop("retriever", "dense")
    if retriever == "hybrid":
        return HybridRAGPipeline(**common, **opts)
    if retriever == "rewrite":
        return QueryRewritePipeline(**common, **opts)
    if retriever == "rerank":
        from orbitra_rag.evaluation.cache import CachedReranker
        from orbitra_rag.rerank import RerankRAGPipeline

        return RerankRAGPipeline(**common, reranker=CachedReranker(), **opts)
    return rag.RAGPipeline(**common)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run name, e.g. baseline / iter1-hybrid")
    parser.add_argument("--pipeline", default="baseline", choices=list(PIPELINES))
    parser.add_argument("--stage", default="all", choices=("all", "retrieval", "e2e"))
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--questions", default="", help="comma-separated question ids (default: all)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rpm", type=float, default=0, help="max LLM requests per minute (0 = no throttle)")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--threshold", type=float, default=None, help="override the reranker threshold")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    qids = {q.strip() for q in args.questions.split(",") if q.strip()} or None
    cases = build_cases(conditions, qids)
    settings = get_settings()
    use_cache = not args.no_cache

    try:
        embedder = CachedEmbeddings(EmbeddingsClient(settings), enabled=use_cache)
        llm = CachedLLM(patient(LLMClient(settings, attempts_per_model=4)), "answer", use_cache, args.rpm)
        # One fixed judge model (no fallback chain), so that verdicts of different runs are comparable.
        # The default is the most available free-tier model; the larger models were mostly 429/503.
        judge_models = [os.getenv("JUDGE_MODEL", settings.chat_model)]
        judge = CachedLLM(
            patient(LLMClient(settings, temperature=0.0, attempts_per_model=8, models=judge_models)), "judge", use_cache, args.rpm
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 1

    if args.threshold is not None:
        PIPELINES[args.pipeline]["threshold"] = args.threshold
    pipeline = build_pipeline(args.pipeline, embedder, llm, args.top_k)
    config = {
        "pipeline": args.pipeline,
        "conditions": list(conditions),
        "questions": sorted(qids) if qids else "all",
        "cases": len(cases),
        "top_k": args.top_k,
        "embedding_model": settings.embedding_model,
        "chat_models": llm.models,
        "judge_models": judge.models,
        "pipeline_options": PIPELINES[args.pipeline],
        "system_prompt_sha": hashlib.sha256(pipeline.system_prompt.encode()).hexdigest()[:12],
    }
    print(f"Run '{args.run}': {len(cases)} cases ({len(conditions)} conditions), pipeline={args.pipeline}")

    # one batched embeddings request instead of one request per query
    embedder.embed_documents([c.query for c in cases])

    summary, records = {}, {}
    started = time.perf_counter()
    if args.stage in ("all", "retrieval"):
        res = run_retrieval(pipeline, cases, top_k=args.top_k)
        summary["retrieval"], records["retrieval"] = res.summary, res.records
    if args.stage in ("all", "e2e"):
        res = run_e2e(pipeline, judge, cases, top_k=args.top_k)
        summary["e2e"], records["e2e"] = res.summary, res.records

    run_dir = write_run(args.run, config, summary, records)
    print(f"\nDone in {time.perf_counter() - started:.0f}s. API calls: embeddings {embedder.api_calls}, "
          f"answer LLM {llm.api_calls} (cached {llm.cache_hits}), judge {judge.api_calls} (cached {judge.cache_hits})")
    print(f"Report: {run_dir / 'report.md'}")
    for key, value in headline({**summary}).items():
        if value is not None:
            print(f"  {key:22s} {value:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
