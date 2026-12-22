"""Offline unit tests for the evaluation harness (metrics, dataset conditions, judge parsing, runner)."""

from __future__ import annotations

import unittest

from orbitra_rag.evaluation.dataset import CONDITIONS, add_noise, add_typos, build_cases, load_questions
from orbitra_rag.evaluation.judge import parse_verdict
from orbitra_rag.evaluation.metrics import percentile, retrieval_metrics
from orbitra_rag.evaluation.runner import run_e2e, run_retrieval
from orbitra_rag.llm import ChatResponse
from orbitra_rag.rag import RAGResult
from orbitra_rag.vector_store import SearchHit


class MetricsTest(unittest.TestCase):
    def test_retrieval_metrics(self):
        m = retrieval_metrics(["a", "b", "g1", "c", "g2"], ["g1", "g2", "g3"])
        self.assertEqual(m["hit@1"], 0.0)
        self.assertEqual(m["hit@3"], 1.0)
        self.assertAlmostEqual(m["recall@5"], 2 / 3)
        self.assertAlmostEqual(m["rr"], 1 / 3)

    def test_miss(self):
        m = retrieval_metrics(["a", "b"], ["g"])
        self.assertEqual((m["hit@5"], m["rr"], m["rank"]), (0.0, 0.0, 0.0))

    def test_percentile(self):
        self.assertEqual(percentile([5, 1, 3, 2, 4], 50), 3)
        self.assertEqual(percentile(range(1, 101), 95), 95)


class DatasetTest(unittest.TestCase):
    def test_every_answerable_question_has_gold_chunks(self):
        for q in load_questions():
            self.assertEqual(q.answerable, bool(q.expected_chunks), q.id)

    def test_generated_variants_are_deterministic(self):
        self.assertEqual(add_noise("Coffee machine shows C4", "q08"), add_noise("Coffee machine shows C4", "q08"))
        self.assertEqual(add_typos("Thermostat displays H4", "q20"), add_typos("Thermostat displays H4", "q20"))

    def test_typos_keep_codes(self):
        text = add_typos("My robot vacuum says E06. What should I do?", "q01")
        self.assertIn("e06", text)
        self.assertNotIn("?", text)

    def test_build_cases_all_conditions(self):
        cases = build_cases()
        self.assertEqual(len(cases), len(load_questions()) * len(CONDITIONS))
        self.assertTrue(all(c.query.strip() for c in cases))


class JudgeParsingTest(unittest.TestCase):
    def test_fenced_json(self):
        v = parse_verdict('```json\n{"correctness": 4, "faithful": true, "refused": false, "reason": "ok"}\n```')
        self.assertEqual((v["correctness"], v["faithful"], v["refused"]), (4, True, False))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            parse_verdict("no json here")


def hit(cid: str) -> SearchHit:
    return SearchHit(id=cid, score=0.5, payload={"chunk_id": cid, "doc_id": cid.split("#")[0], "section": "s", "text": "t"})


class FakePipeline:
    def __init__(self):
        self.llm = type("L", (), {"api_calls": 0, "cache_hits": 0})()

    def retrieve(self, query, product_id=None, top_k=5):
        return [hit("error-codes#robovac-r7-e06"), hit("x#y")][:top_k], {}

    def answer(self, query, top_k=5):
        self.llm.api_calls += 1
        return RAGResult(query, "E06 means LiDAR blocked [1]", [hit("error-codes#robovac-r7-e06")],
                         {"embedding_s": 0.1, "llm_s": 1.0}, {"total_tokens": 900}, "fake-model")


class FakeJudge:
    def chat(self, messages):
        return ChatResponse('{"correctness": 5, "faithful": true, "refused": false, "reason": "ok"}', "judge", 0.1)


class RunnerTest(unittest.TestCase):
    def test_retrieval_and_e2e(self):
        cases = build_cases(("clean", "typos"), {"q01", "q30"})
        r = run_retrieval(FakePipeline(), cases)
        self.assertEqual(len(r.records), 2 * 2 * 2)  # questions x conditions x filter modes
        self.assertEqual(r.summary["none"]["ALL"]["hit@1"], 1.0)

        e = run_e2e(FakePipeline(), FakeJudge(), cases)
        all_ = e.summary["ALL"]
        self.assertEqual(all_["pass_rate"], 1.0)
        self.assertEqual(all_["tokens_avg"], 900)
        self.assertAlmostEqual(all_["latency_p50"], 1.1)
        self.assertEqual(all_["llm_calls_avg"], 1)


class ContextMetricsTest(unittest.TestCase):
    def test_context_precision_recall(self):
        m = retrieval_metrics(["g1", "x"], ["g1", "g2"])
        self.assertEqual((m["ctx_n"], m["ctx_precision"], m["ctx_recall"], m["ctx_hit"]), (2.0, 0.5, 0.5, 1.0))

    def test_bootstrap(self):
        from orbitra_rag.evaluation.metrics import bootstrap_ci, paired_bootstrap_relative

        lo, hi = bootstrap_ci([[1.0], [0.0], [1.0], [1.0]])
        self.assertTrue(0.0 <= lo <= 0.75 <= hi <= 1.0)
        point, lo, hi = paired_bootstrap_relative({"a": [0.2], "b": [0.4]}, {"a": [0.4], "b": [0.8]})
        self.assertAlmostEqual(point, 1.0)
        self.assertAlmostEqual(lo, 1.0)


if __name__ == "__main__":
    unittest.main()
