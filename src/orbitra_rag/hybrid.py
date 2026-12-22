"""Hybrid retrieval: dense vector search (Qdrant) + lexical BM25, fused with Reciprocal Rank Fusion.

Dense embeddings capture meaning and work across languages; BM25 is exact on rare tokens the
embedding blurs: error codes (E06, C4), model names (PureFlow, Care+), numbers and section terms.
RRF combines the two rankings without needing comparable scores:

    score(chunk) = sum over retrievers of  weight / (k + rank)

The knowledge base is small (116 chunks), so the BM25 index is built in memory from
data/processed/chunks.jsonl, the same file that is ingested into Qdrant.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from .config import PROJECT_ROOT
from .rag import RAGPipeline
from .vector_store import SearchHit

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

STOPWORDS = set(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
    doing have has had having i me my we our you your he she it its they them their this that these those
    what which who whom when where why how can could should would will shall may might must not no yes so
    than too very just about into over under again then once there here all any both each few more most
    other some such only own same up down out off also please hi hello thanks thank get got""".split()
)
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS or (len(tok) < 2 and not tok.isdigit()):
            continue
        # light English stemming: plural / possessive "s" (filters -> filter)
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and tok.isalpha():
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 20, product_id: str | None = None) -> list[tuple[dict, float]]:
        terms = [t for t in tokenize(query) if t in self.idf]
        scored = []
        for chunk, doc, dl in zip(self.chunks, self.docs, self.lengths):
            if product_id and chunk.get("product_id") not in (product_id, "all"):
                continue
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    score += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def rrf_fuse(rankings: list[tuple[list[str], float]], k: int = 60) -> list[tuple[str, float]]:
    """rankings: [(ids in rank order, weight)] -> [(id, fused score)] best first."""
    scores: dict[str, float] = {}
    for ids, weight in rankings:
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRAGPipeline(RAGPipeline):
    """RAGPipeline whose retrieve() fuses dense and BM25 rankings; generation is unchanged."""

    def __init__(
        self,
        *args,
        bm25: BM25Index | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.bm25 = bm25 or BM25Index(load_chunks())
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, question: str, product_id: str | None = None, top_k: int | None = None):
        k = top_k or self.top_k
        dense_hits, timings = super().retrieve(question, product_id, max(self.candidates, k))
        t0 = time.perf_counter()
        lexical = self.bm25.search(question, self.candidates, product_id)
        by_id = {h.payload["chunk_id"]: h for h in dense_hits}
        for chunk, _ in lexical:
            if chunk["chunk_id"] not in by_id:
                by_id[chunk["chunk_id"]] = SearchHit(id=chunk["chunk_id"], score=0.0, payload=chunk)
        fused = rrf_fuse(
            [
                ([h.payload["chunk_id"] for h in dense_hits], self.dense_weight),
                ([c["chunk_id"] for c, _ in lexical], self.bm25_weight),
            ],
            self.rrf_k,
        )
        hits = [SearchHit(id=by_id[cid].id, score=score, payload=by_id[cid].payload) for cid, score in fused[:k]]
        timings["bm25_fusion_s"] = time.perf_counter() - t0
        return hits, timings
