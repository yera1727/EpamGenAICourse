"""Query rewriting before retrieval (pre-retrieval optimisation).

Customers write with greetings and stories, typos, their own words and in other languages, while the
knowledge base is English documentation. One cheap LLM call turns the message into a short English
search query in the documentation's vocabulary; retrieval then uses

* mode "replace": only the rewritten query, or
* mode "fuse":    both the original and the rewritten query (two dense rankings fused with RRF),
                  so a bad rewrite cannot lose what the original query already found.

The answer is still generated for the customer's original question (language, details, tone).
"""

from __future__ import annotations

import time

from .hybrid import rrf_fuse
from .rag import RAGPipeline
from .vector_store import SearchHit

REWRITE_SYSTEM_PROMPT = """You turn customer messages into search queries for the documentation of Orbitra Home \
products: RoboVac R7 robot vacuum (LiDAR navigation, mopping module, dock, maps, no-go zones, error codes E01-E09), \
BrewMate C3 coffee machine (grinder, brew group, descaling, PureFlow water filter, error codes C1-C6), \
AirPure A5 air purifier (HEPA + carbon filter cartridge, air quality indicator, CADR, error codes F1-F4), \
ThermoSmart T2 thermostat (heating systems, compatibility, eco mode, geofencing, error codes H1-H4), \
warranty, Orbitra Care+ extended warranty, returns, support contacts, firmware release notes.

Write ONE short search query in English that keeps every fact needed to find the answer: product, error codes, \
numbers, the actual problem or question. Remove greetings, stories and politeness. Fix typos. Translate to English. \
Use the documentation's terms for things the customer describes in their own words. \
Do not answer the question. Output only the query."""


class QueryRewritePipeline(RAGPipeline):
    def __init__(self, *args, mode: str = "fuse", rrf_k: int = 60, candidates: int = 20, rewriter=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if mode not in ("replace", "fuse"):
            raise ValueError("mode must be 'replace' or 'fuse'")
        self.mode = mode
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.rewriter = rewriter or self.llm
        self.last_rewrite = ""
        self.last_rewrite_tokens = 0

    def rewrite(self, question: str) -> str:
        response = self.rewriter.chat(
            [{"role": "system", "content": REWRITE_SYSTEM_PROMPT}, {"role": "user", "content": question.strip()}]
        )
        self.last_rewrite_tokens = response.usage.get("total_tokens", 0)
        rewritten = response.text.strip().strip('"').splitlines()[0].strip() if response.text.strip() else ""
        return rewritten or question

    def retrieve(self, question: str, product_id: str | None = None, top_k: int | None = None):
        k = top_k or self.top_k
        t0 = time.perf_counter()
        rewritten = self.rewrite(question)
        rewrite_s = time.perf_counter() - t0
        self.last_rewrite = rewritten
        if self.mode == "replace":
            hits, timings = super().retrieve(rewritten, product_id, k)
        else:
            n = max(self.candidates, k)
            orig_hits, timings = super().retrieve(question, product_id, n)
            new_hits, t2 = super().retrieve(rewritten, product_id, n)
            timings = {key: timings[key] + t2[key] for key in timings}
            by_id = {h.payload["chunk_id"]: h for h in [*new_hits, *orig_hits]}
            fused = rrf_fuse(
                [([h.payload["chunk_id"] for h in orig_hits], 1.0), ([h.payload["chunk_id"] for h in new_hits], 1.0)],
                self.rrf_k,
            )
            hits = [SearchHit(id=by_id[cid].id, score=s, payload=by_id[cid].payload) for cid, s in fused[:k]]
        timings["rewrite_s"] = rewrite_s
        return hits, timings
