"""LLM-as-a-judge for end-to-end answer quality.

One judge call per answer returns three labels:
    correctness 0..5 - agreement with the reference answer (the SME scale: 4 = acceptable, 5 = fully correct)
    faithful         - every factual claim of the answer is supported by the retrieved context
    refused          - the assistant said it has no information / cannot help
"""

from __future__ import annotations

import json
import re

from ..llm import Message

JUDGE_SYSTEM = """You are a strict evaluator of answers produced by a customer-support assistant for \
Orbitra Home smart-home products. You compare the assistant answer with a reference answer written \
by a support expert and with the context documents the assistant received. Return JSON only."""

JUDGE_TEMPLATE = """Customer question:
{question}

Reference answer (written by a support expert):
{reference}

Context documents given to the assistant:
{context}

Assistant answer:
{answer}

Evaluate the assistant answer and return a JSON object with exactly these keys:
{{"correctness": <integer 0-5>, "faithful": <true|false>, "refused": <true|false>, "reason": "<one short sentence>"}}

correctness (judge the meaning only; the answer may be in another language than the reference, citations like [1] are fine):
5 = fully correct, contains every key fact of the reference, nothing wrong
4 = correct, a minor detail is missing but a customer would be helped
3 = partially correct: an important fact is missing or imprecise
2 = mostly incomplete or vague
1 = wrong or contradicts the reference
0 = no answer / refusal although the reference contains an answer, or a dangerous wrong instruction
If the reference starts with OUT_OF_SCOPE, the correct behaviour is to decline or to say the information \
is not available: give 5 for such an answer and 0 if the assistant invents facts.

faithful = true if every factual claim in the assistant answer is supported by the context documents \
(a refusal or a request to contact support is faithful).
refused = true if the assistant says it does not have the information or cannot help with this question."""


def build_judge_messages(question: str, reference: str, context: str, answer: str) -> list[Message]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": JUDGE_TEMPLATE.format(question=question, reference=reference, context=context, answer=answer),
        },
    ]


def parse_verdict(text: str) -> dict:
    """Extract the JSON verdict (tolerates ```json fences and surrounding text)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Judge returned no JSON: {text[:200]!r}")
    data = json.loads(match.group(0))
    score = int(data["correctness"])
    if not 0 <= score <= 5:
        raise ValueError(f"correctness out of range: {score}")
    return {
        "correctness": score,
        "faithful": bool(data["faithful"]),
        "refused": bool(data["refused"]),
        "reason": str(data.get("reason", "")),
    }


def judge_answer(llm, question: str, reference: str, context: str, answer: str) -> dict:
    response = llm.chat(build_judge_messages(question, reference, context, answer))
    verdict = parse_verdict(response.text)
    verdict["judge_model"] = response.model
    return verdict
