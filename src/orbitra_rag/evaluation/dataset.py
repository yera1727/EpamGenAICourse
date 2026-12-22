"""Evaluation dataset: golden questions x operational conditions.

Every golden question (data/eval/eval_questions.jsonl) is asked in several *conditions* that model
how real customers write to support:

    clean       - the original, well-formed question
    noisy       - the question wrapped in greetings / personal story / thanks (generated, seeded)
    typos       - lower-cased, no punctuation, random character typos (generated, seeded)
    colloquial  - hand-written paraphrase with different vocabulary ("the spinning thing on top")
    ru          - hand-written Russian translation (the knowledge base is English-only)

Generated variants are deterministic (seeded by question id), so every run measures the same queries.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import DATA_DIR

EVAL_DIR = DATA_DIR / "eval"
CONDITIONS = ("clean", "noisy", "typos", "colloquial", "ru")

_NOISE_PREFIXES = (
    "Hi there! Hope you are having a nice day.",
    "Hello, my wife asked me to write to you because she is busy with the kids today.",
    "Good morning! I bought a couple of things in your shop last month and I'm mostly happy, but",
    "Hey, sorry to bother you on a weekend, I'm really not good with technology.",
    "Hi! My name is Alex, I live in a small flat with two cats and a very old dog.",
    "Hello support team, I have been a loyal customer for years and recommended you to my friends.",
)
_NOISE_SUFFIXES = (
    "Thanks a lot in advance!",
    "Please answer quickly, it's urgent.",
    "I would really appreciate your help, have a great day.",
    "Many thanks and best regards from a tired customer.",
    "Thank you!! :)",
)


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    product_id: str
    expected_answer: str
    expected_sources: tuple[str, ...]
    expected_chunks: tuple[str, ...]
    category: str

    @property
    def answerable(self) -> bool:
        return bool(self.expected_sources)


@dataclass(frozen=True)
class EvalCase:
    question: EvalQuestion
    condition: str
    query: str  # the text actually sent to the system

    @property
    def case_id(self) -> str:
        return f"{self.question.id}:{self.condition}"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_questions(path: Path = EVAL_DIR / "eval_questions.jsonl") -> list[EvalQuestion]:
    return [
        EvalQuestion(
            id=q["id"],
            question=q["question"],
            product_id=q["product_id"],
            expected_answer=q["expected_answer"],
            expected_sources=tuple(q["expected_sources"]),
            expected_chunks=tuple(q.get("expected_chunks", [])),
            category=q["category"],
        )
        for q in _read_jsonl(path)
    ]


def load_variants(path: Path = EVAL_DIR / "query_variants.jsonl") -> dict[str, dict[str, str]]:
    return {v["id"]: v for v in _read_jsonl(path)}


def add_noise(text: str, seed: str) -> str:
    rng = random.Random(f"{seed}-noise")
    body = text[0].lower() + text[1:] if text[:2] != text[:2].upper() else text
    if body[-1] not in "?!.":
        body += "."
    return f"{rng.choice(_NOISE_PREFIXES)} {body} {rng.choice(_NOISE_SUFFIXES)}"


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word) - 1)
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def add_typos(text: str, seed: str, rate: float = 0.3) -> str:
    """Lower-case, strip punctuation and put character typos into ~30% of the longer words.

    Tokens containing digits (error codes E06, C4, model names R7, 18) are kept intact: customers
    copy codes from the display, they rarely misspell them.
    """
    rng = random.Random(f"{seed}-typos")
    words = re.sub(r"[?!.,]", "", text).lower().split()
    out = []
    for w in words:
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            w = _typo(w, rng)
        out.append(w)
    return " ".join(out)


def build_cases(conditions: tuple[str, ...] = CONDITIONS, question_ids: set[str] | None = None) -> list[EvalCase]:
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"Unknown conditions: {sorted(unknown)}; available: {CONDITIONS}")
    questions = load_questions()
    variants = load_variants()
    cases = []
    for q in questions:
        if question_ids and q.id not in question_ids:
            continue
        for cond in conditions:
            if cond == "clean":
                query = q.question
            elif cond == "noisy":
                query = add_noise(q.question, q.id)
            elif cond == "typos":
                query = add_typos(q.question, q.id)
            else:
                query = variants[q.id][cond]
            cases.append(EvalCase(question=q, condition=cond, query=query))
    return cases
