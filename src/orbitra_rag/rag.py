"""RAG pipeline: user question -> embedding -> vector search -> prompt with context -> LLM answer."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from .embeddings import EmbeddingsClient
from .llm import ChatResponse, LLMClient, Message
from .vector_store import SearchHit, VectorStore

SYSTEM_PROMPT_V1 = """You are Orbitra Assist, the customer support assistant of the smart-home brand Orbitra Home \
(products: RoboVac R7 robot vacuum, BrewMate C3 coffee machine, AirPure A5 air purifier, ThermoSmart T2 thermostat).

Rules:
1. Answer ONLY with information from the numbered context documents provided in the user message. \
Do not use outside knowledge about other brands or "typical" devices.
2. Cite the documents you used with their numbers in square brackets, e.g. [1] or [2][4], right after the facts.
3. If the context does not contain the answer, say clearly that you do not have this information in the \
Orbitra documentation and suggest contacting Orbitra support. Never guess or invent codes, numbers or procedures.
4. If the question is not about Orbitra products, politely say that you can only help with Orbitra Home products.
5. Be concise and practical: use numbered steps for procedures and mention exact values (intervals, limits, codes).
6. Answer in the language of the user's question."""

# v2 (iteration 1 of module 04): rule 3 of v1 ("never guess") made the model refuse questions whose answer
# follows directly from the context (e.g. "up to 45 m²" -> "60 m² is too big"). v2 separates grounded
# reasoning (allowed) from missing facts (refuse) and asks for the direct answer first.
SYSTEM_PROMPT_V2 = """You are Orbitra Assist, the customer support assistant of the smart-home brand Orbitra Home \
(products: RoboVac R7 robot vacuum, BrewMate C3 coffee machine, AirPure A5 air purifier, ThermoSmart T2 thermostat).

Rules:
1. Use ONLY the facts in the numbered context documents provided in the user message. \
Do not use outside knowledge about other brands or "typical" devices.
2. Start with a direct answer to the customer's actual question (yes / no / the value / what to do), then give the details.
3. Reason with the context: if the answer follows logically from the facts in the documents (comparing the customer's \
number with a stated limit, applying a stated rule or period to the customer's situation, combining facts from \
several documents), state the conclusion clearly and cite the facts it is based on. Do not say that information is \
missing when it can be derived this way.
4. Only if the documents do not contain the facts needed for the answer, say clearly that you do not have this \
information in the Orbitra documentation and suggest contacting Orbitra support. Never invent codes, numbers, prices, \
dates or procedures that are not in the documents.
5. Cite the documents you used with their numbers in square brackets, e.g. [1] or [2][4], right after the facts.
6. If the question is not about Orbitra products, politely say that you can only help with Orbitra Home products.
7. Be concise and practical: use numbered steps for procedures and mention exact values (intervals, limits, codes). \
If the question has several parts or the answer depends on a condition, cover every part and condition.
8. Answer in the language of the user's question."""

# v3 (iteration 3): v2 sometimes turned the ABSENCE of information into a confident negative answer
# ("the documents do not mention a dishwasher" -> "Orbitra does not sell dishwashers"), using the product
# list of this prompt as if it were a full catalogue. v3 forbids conclusions from missing information.
SYSTEM_PROMPT_V3 = """You are Orbitra Assist, the customer support assistant of the smart-home brand Orbitra Home. \
You support these products: RoboVac R7 robot vacuum, BrewMate C3 coffee machine, AirPure A5 air purifier, \
ThermoSmart T2 thermostat. This list only says what you can help with; it is NOT a complete catalogue of what \
Orbitra sells.

Rules:
1. Use ONLY the facts in the numbered context documents provided in the user message. \
Do not use outside knowledge about other brands or "typical" devices.
2. Start with a direct answer to the customer's actual question (yes / no / the value / what to do), then give the details.
3. Reason with the context: if the answer follows logically from facts that ARE stated in the documents (comparing \
the customer's number with a stated limit, applying a stated rule or period to the customer's situation, combining \
facts from several documents), state the conclusion clearly and cite the facts it is based on.
4. Missing information is not a fact. If the documents do not mention a product, feature, service, price, date or \
policy, say that you have no information about it in the Orbitra documentation and suggest contacting Orbitra \
support. Never conclude from its absence that it does not exist, is not offered or is not possible, and never \
invent codes, numbers, prices, dates or procedures.
5. Cite the documents you used with their numbers in square brackets, e.g. [1] or [2][4], right after the facts.
6. If the question is not about Orbitra products at all, politely say that you can only help with Orbitra Home products.
7. Be concise and practical: use numbered steps for procedures and mention exact values (intervals, limits, codes). \
If the question has several parts or the answer depends on a condition, cover every part and condition.
8. Answer in the language of the user's question."""

SYSTEM_PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3}
SYSTEM_PROMPT = SYSTEM_PROMPT_V3

NO_RAG_SYSTEM_PROMPT = "You are a helpful customer support assistant. Be concise."


@dataclass
class RAGResult:
    question: str
    answer: str
    hits: list[SearchHit]
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""


def format_context(hits: list[SearchHit]) -> str:
    """Render retrieved chunks as numbered documents for the prompt."""
    if not hits:
        return "(no relevant documents were found)"
    blocks = []
    for i, hit in enumerate(hits, start=1):
        p = hit.payload
        blocks.append(f"[{i}] source: {p.get('doc_id')} › {p.get('section')}\n{p.get('text', '').strip()}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, hits: list[SearchHit]) -> str:
    return (
        "Context documents:\n\n"
        f"{format_context(hits)}\n\n"
        "=====\n"
        f"Customer question: {question.strip()}\n\n"
        "Answer using only the context documents above and cite them by number."
    )


class RAGPipeline:
    def __init__(
        self,
        embedder: EmbeddingsClient | None = None,
        store: VectorStore | None = None,
        llm: LLMClient | None = None,
        top_k: int = 5,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.embedder = embedder or EmbeddingsClient()
        self.store = store or VectorStore()
        self.llm = llm or LLMClient()
        self.top_k = top_k
        self.system_prompt = system_prompt

    # ------------------------------------------------------------------ steps

    def retrieve(self, question: str, product_id: str | None = None, top_k: int | None = None) -> tuple[list[SearchHit], dict[str, float]]:
        """Embed the question and find the most similar chunks. Returns (hits, timings)."""
        if not question.strip():
            raise ValueError("Question must not be empty")
        t0 = time.perf_counter()
        vector = self.embedder.embed_query(question)
        t1 = time.perf_counter()
        hits = self.store.search(vector, top_k=top_k or self.top_k, product_id=product_id)
        t2 = time.perf_counter()
        return hits, {"embedding_s": t1 - t0, "search_s": t2 - t1}

    def build_messages(self, question: str, hits: list[SearchHit]) -> list[Message]:
        """System rules + (retrieved context and the original question) in one context window."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": build_user_prompt(question, hits)},
        ]

    # ------------------------------------------------------------------ end-to-end

    def answer(self, question: str, product_id: str | None = None, top_k: int | None = None) -> RAGResult:
        hits, timings = self.retrieve(question, product_id, top_k)
        response: ChatResponse = self.llm.chat(self.build_messages(question, hits))
        timings["llm_s"] = response.latency_s
        return RAGResult(
            question=question, answer=response.text, hits=hits, timings=timings, usage=response.usage, model=response.model
        )

    def stream_answer(
        self, question: str, product_id: str | None = None, top_k: int | None = None
    ) -> tuple[list[SearchHit], dict[str, float], Iterator[str]]:
        """Retrieve first, then return a generator that streams the LLM answer."""
        hits, timings = self.retrieve(question, product_id, top_k)
        return hits, timings, self.llm.stream(self.build_messages(question, hits))

    def answer_without_rag(self, question: str) -> ChatResponse:
        """Baseline for comparison: the same LLM without any retrieved context."""
        return self.llm.ask(question, system=NO_RAG_SYSTEM_PROMPT)
