"""Offline unit tests for the retrieval variants evaluated in iteration 2 (BM25 + RRF, query rewriting)."""

from __future__ import annotations

import unittest

from orbitra_rag.hybrid import BM25Index, HybridRAGPipeline, rrf_fuse, tokenize
from orbitra_rag.llm import ChatResponse
from orbitra_rag.query_rewrite import QueryRewritePipeline
from orbitra_rag.vector_store import SearchHit

CHUNKS = [
    {"chunk_id": "codes#e06", "product_id": "robovac-r7", "text": "E06 LiDAR cover blocked. Clean the LiDAR cover."},
    {"chunk_id": "codes#c4", "product_id": "brewmate-c3", "text": "C4 water tank empty. Fill the water tank."},
    {"chunk_id": "warranty#filters", "product_id": "all", "text": "Filters and other consumables are not covered."},
]


def chunk_hit(cid: str, score: float = 0.5) -> SearchHit:
    chunk = next(c for c in CHUNKS if c["chunk_id"] == cid)
    return SearchHit(id=cid, score=score, payload=chunk)


class FakeEmbedder:
    def __init__(self):
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return [0.0]


class FakeStore:
    """Dense ranking that ignores the query: c4, filters, e06."""

    def search(self, vector, top_k=5, product_id=None):
        hits = [chunk_hit("codes#c4"), chunk_hit("warranty#filters"), chunk_hit("codes#e06")]
        return [h for h in hits if not product_id or h.payload["product_id"] in (product_id, "all")][:top_k]


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return ChatResponse(text=self.text, model="fake", latency_s=0.1, usage={"total_tokens": 42})


class BM25Test(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Are the Filters covered? E06!"), ["filter", "covered", "e06"])

    def test_exact_code_ranks_first_and_filter_applies(self):
        index = BM25Index(CHUNKS)
        self.assertEqual(index.search("robot shows e06")[0][0]["chunk_id"], "codes#e06")
        self.assertEqual(index.search("e06", product_id="brewmate-c3"), [])

    def test_rrf(self):
        fused = rrf_fuse([(["a", "b", "c"], 1.0), (["c", "a"], 1.0)], k=10)
        self.assertEqual([cid for cid, _ in fused], ["a", "c", "b"])


class HybridPipelineTest(unittest.TestCase):
    def test_bm25_lifts_exact_code_match(self):
        rag = HybridRAGPipeline(embedder=FakeEmbedder(), store=FakeStore(), llm=FakeLLM(""), bm25=BM25Index(CHUNKS), rrf_k=1)
        hits, timings = rag.retrieve("E06 on my robot", top_k=2)
        self.assertEqual(hits[0].payload["chunk_id"], "codes#e06")
        self.assertIn("bm25_fusion_s", timings)


class QueryRewriteTest(unittest.TestCase):
    def test_replace_searches_with_rewritten_query(self):
        embedder, llm = FakeEmbedder(), FakeLLM('"warranty coverage for filters"\n')
        rag = QueryRewritePipeline(embedder=embedder, store=FakeStore(), llm=llm, mode="replace")
        _, timings = rag.retrieve("Привет! Фильтры покрываются гарантией?")
        self.assertEqual(embedder.queries, ["warranty coverage for filters"])
        self.assertEqual(rag.last_rewrite_tokens, 42)
        self.assertIn("rewrite_s", timings)

    def test_fuse_uses_both_queries_and_answer_uses_original(self):
        embedder, llm = FakeEmbedder(), FakeLLM("filters warranty")
        rag = QueryRewritePipeline(embedder=embedder, store=FakeStore(), llm=llm, mode="fuse")
        rag.answer("are filters free?")
        self.assertEqual(embedder.queries, ["are filters free?", "filters warranty"])
        self.assertIn("are filters free?", llm.calls[-1][-1]["content"])  # generation sees the original question

    def test_empty_rewrite_falls_back_to_original(self):
        embedder = FakeEmbedder()
        rag = QueryRewritePipeline(embedder=embedder, store=FakeStore(), llm=FakeLLM("  "), mode="replace")
        rag.retrieve("E06?")
        self.assertEqual(embedder.queries, ["E06?"])


class FakeReranker:
    """Relevance = 0.9 for chunks mentioning a word of the query, else 0.1."""

    def score(self, query, texts):
        words = {w.lower().strip("?") for w in query.split()}
        return [0.9 if words & {w.lower().strip(".") for w in t.split()} else 0.1 for t in texts]


class RerankTest(unittest.TestCase):
    def test_select_context_bounds(self):
        from orbitra_rag.rerank import select_context

        scored = [(chunk_hit("codes#c4"), 0.2), (chunk_hit("codes#e06"), 0.95), (chunk_hit("warranty#filters"), 0.7)]
        ids = lambda xs: [h.payload["chunk_id"] for h, _ in xs]
        self.assertEqual(ids(select_context(scored, 0.5, 1, 5)), ["codes#e06", "warranty#filters"])
        self.assertEqual(ids(select_context(scored, 0.5, 1, 1)), ["codes#e06"])
        self.assertEqual(ids(select_context(scored, 0.99, 1, 5)), ["codes#e06"])  # min_k keeps the best one
        self.assertEqual(ids(select_context(scored, 0.0, 1, 5, relative=0.5)), ["codes#e06", "warranty#filters"])
        self.assertEqual(len(select_context(scored, 0.0, 1, 5, relative=0.1)), 3)

    def test_pipeline_reorders_and_cuts(self):
        from orbitra_rag.rerank import RerankRAGPipeline

        rag = RerankRAGPipeline(embedder=FakeEmbedder(), store=FakeStore(), llm=FakeLLM(""), reranker=FakeReranker(), threshold=0.5, relative=0.0)
        hits, timings = rag.retrieve("LiDAR blocked?")
        self.assertEqual([h.payload["chunk_id"] for h in hits], ["codes#e06"])
        self.assertIn("rerank_s", timings)


if __name__ == "__main__":
    unittest.main()
