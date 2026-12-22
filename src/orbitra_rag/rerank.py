"""Two-stage retrieval: dense recall -> cross-encoder re-ranking -> adaptive context cut-off.

Stage 1 (bi-encoder, Qdrant) is fast but scores the query and each chunk independently, so it is good
at *recall* and poor at deciding which of the top candidates really answer the question.
Stage 2 (cross-encoder) reads the query and a chunk *together* and outputs a relevance probability.
That probability is good enough to decide not only the order but also **how many** chunks to send:
instead of always top-5, only chunks whose score is at least `relative` x the best score (and at least
`threshold`) go to the LLM, at least `min_k` and at most `max_k` of them. The cut-off (relative 0.02) was
chosen on half of the golden questions and checked on the other half (REPORT.md, Part 5).
Fewer, more relevant chunks = higher context precision, fewer tokens, less distraction.

The reranker runs locally (sentence-transformers, CPU), so it costs no LLM API quota.
Default model: BAAI/bge-reranker-v2-m3 (multilingual, handles the Russian queries against the English KB).
"""

from __future__ import annotations

import math
import os
import time

from .rag import RAGPipeline
from .vector_store import SearchHit

DEFAULT_RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class CrossEncoderReranker:
    """Thin wrapper over sentence-transformers CrossEncoder that returns relevance probabilities."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, max_length: int = 512, batch_size: int = 16) -> None:
        from sentence_transformers import CrossEncoder  # heavy import, only when reranking is used
        import torch

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length, device="cpu", activation_fn=torch.nn.Identity())

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        logits = self.model.predict([(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False)
        return [sigmoid(float(x)) for x in logits]


def select_context(
    scored: list[tuple[SearchHit, float]], threshold: float, min_k: int, max_k: int, relative: float = 0.0
) -> list[tuple[SearchHit, float]]:
    """Sort by reranker score and keep chunks with score >= max(threshold, relative * best score),
    bounded to [min_k, max_k]. The relative cut adapts to the query: a confident best match removes
    weak candidates, while for a hard query (all scores low) several candidates are kept."""
    ranked = sorted(scored, key=lambda x: x[1], reverse=True)
    if not ranked:
        return []
    cut = max(threshold, relative * ranked[0][1])
    keep = [x for x in ranked if x[1] >= cut][:max_k]
    if len(keep) < min_k:
        keep = ranked[:min_k]
    return keep


class RerankRAGPipeline(RAGPipeline):
    def __init__(
        self,
        *args,
        reranker=None,
        candidates: int = 10,
        threshold: float = 0.0,
        relative: float = 0.02,
        min_k: int = 1,
        max_k: int = 5,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reranker = reranker or CrossEncoderReranker()
        self.candidates = candidates
        self.threshold = threshold
        self.relative = relative
        self.min_k = min_k
        self.max_k = max_k

    def retrieve(self, question: str, product_id: str | None = None, top_k: int | None = None):
        # top_k from the caller is the upper bound of the context size
        max_k = min(top_k or self.max_k, self.max_k)
        dense_hits, timings = super().retrieve(question, product_id, self.candidates)
        t0 = time.perf_counter()
        scores = self.reranker.score(question, [h.payload.get("text", "") for h in dense_hits])
        selected = select_context(list(zip(dense_hits, scores)), self.threshold, self.min_k, max_k, self.relative)
        timings["rerank_s"] = time.perf_counter() - t0
        hits = [SearchHit(id=h.id, score=s, payload=h.payload) for h, s in selected]
        return hits, timings
