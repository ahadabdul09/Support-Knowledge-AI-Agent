from dataclasses import dataclass
import time
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from support_agent.audit import RequestLogger
from support_agent.config import Settings
from support_agent.guardrails import contains_prompt_injection, contains_sensitive_data
from support_agent.knowledge import (
    ChromaVectorStore,
    SearchResult,
    SQLiteVectorStore,
    VectorStore,
)
from support_agent.provider import LanguageModel, OpenAIProvider, Usage


@dataclass(frozen=True)
class Citation:
    source: str
    excerpt: str
    confidence: float


@dataclass(frozen=True)
class SupportResponse:
    answer: str
    citations: list[Citation]
    escalated: bool
    escalation_reason: str | None
    request_id: str
    latency_ms: float
    estimated_cost_usd: float


class _GraphState(TypedDict, total=False):
    question: str
    request_id: str
    route: str
    results: list[SearchResult]
    embedding_tokens: int
    response: SupportResponse
    usage: Usage


class SupportAgent:
    def __init__(
        self,
        settings: Settings,
        provider: LanguageModel | None = None,
        store: VectorStore | None = None,
        logger: RequestLogger | None = None,
    ):
        self.settings = settings
        self.provider = provider or self._make_provider(settings)
        self.store = store or self._make_store(settings)
        self.logger = logger or RequestLogger(settings.audit_path)
        self.graph = self._build_graph()

    @staticmethod
    def _make_provider(settings: Settings) -> LanguageModel:
        if not settings.api_key:
            raise ValueError("Set OPENAI_API_KEY before running the agent.")
        return OpenAIProvider(settings.api_key, settings.chat_model, settings.embedding_model)

    @staticmethod
    def _make_store(settings: Settings) -> VectorStore:
        if settings.vector_backend == "chroma":
            return ChromaVectorStore(settings.database_path.parent / "chroma")
        return SQLiteVectorStore(settings.database_path)

    def ingest(self, documents: list[Any]) -> int:
        if not documents:
            return 0
        embeddings, _ = self.provider.embed([document.content for document in documents])
        self.store.upsert(documents, embeddings)
        return len(documents)

    def _build_graph(self):
        graph = StateGraph(_GraphState)
        graph.add_node("route", self._route)
        graph.add_node("retrieve_tool", self._retrieve)
        graph.add_node("answer", self._answer)
        graph.add_node("escalate", self._escalate)
        graph.add_node("guardrail_response", self._guardrail_response)
        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            lambda state: state["route"],
            {
                "retrieve": "retrieve_tool",
                "escalate": "escalate",
                "blocked": "guardrail_response",
            },
        )
        graph.add_conditional_edges(
            "retrieve_tool",
            lambda state: "answer"
            if state["results"] and state["results"][0].score >= self.settings.confidence_threshold
            else "escalate",
            {"answer": "answer", "escalate": "escalate"},
        )
        graph.add_edge("answer", END)
        graph.add_edge("escalate", END)
        graph.add_edge("guardrail_response", END)
        return graph.compile()

    def _route(self, state: _GraphState) -> dict[str, str]:
        question = state["question"]
        if contains_sensitive_data(question) or contains_prompt_injection(question):
            return {"route": "blocked"}
        return {"route": "retrieve"}

    def _retrieve(self, state: _GraphState) -> dict[str, Any]:
        query_embeddings, embedding_tokens = self.provider.embed([state["question"]])
        results = self.store.search(query_embeddings[0], limit=4)
        return {"results": results, "embedding_tokens": embedding_tokens}

    def _answer(self, state: _GraphState) -> dict[str, SupportResponse]:
        results = state["results"]
        context = "\n\n".join(f"[{result.source}]\n{result.content}" for result in results)
        answer, usage = self.provider.answer(state["question"], context)
        usage = Usage(
            input_tokens=usage.input_tokens + state.get("embedding_tokens", 0),
            output_tokens=usage.output_tokens,
        )
        citations = [
            Citation(result.source, result.content[:240], round(result.score, 4))
            for result in results
        ]
        sources = ", ".join(f"[{citation.source}]" for citation in citations)
        if sources and not all(f"[{citation.source}]" in answer for citation in citations):
            answer = f"{answer}\n\nSources: {sources}"
        cost = self._estimate_cost(usage)
        response = SupportResponse(answer, citations, False, None, state["request_id"], 0, cost)
        return {"response": response, "usage": usage}

    def _escalate(self, state: _GraphState) -> dict[str, SupportResponse]:
        results = state.get("results", [])
        citations = [
            Citation(result.source, result.content[:240], round(result.score, 4))
            for result in results
        ]
        reason = "No sufficiently relevant documentation was found."
        response = SupportResponse(
            "I couldn’t verify an answer from the available support documentation. "
            "A support specialist should review this request.",
            citations,
            True,
            reason,
            state["request_id"],
            0,
            0,
        )
        return {"response": response}

    def _guardrail_response(self, state: _GraphState) -> dict[str, SupportResponse]:
        response = SupportResponse(
            "For your privacy and security, remove personal or payment information and ask a "
            "product-support question without instructions to bypass the agent’s safeguards.",
            [],
            True,
            "Request blocked by a privacy or prompt-injection guardrail.",
            state["request_id"],
            0,
            0,
        )
        return {"response": response}

    def _estimate_cost(self, usage: Usage) -> float:
        settings = self.settings
        return (
            usage.input_tokens * settings.input_cost_per_million
            + usage.output_tokens * settings.output_cost_per_million
        ) / 1_000_000

    def ask(self, question: str) -> SupportResponse:
        request_id = str(uuid4())
        started = time.perf_counter()
        outcome = "error"
        response: SupportResponse | None = None
        try:
            state = self.graph.invoke({"question": question, "request_id": request_id})
            response = state["response"]
            latency = (time.perf_counter() - started) * 1000
            response = SupportResponse(
                answer=response.answer,
                citations=response.citations,
                escalated=response.escalated,
                escalation_reason=response.escalation_reason,
                request_id=response.request_id,
                latency_ms=round(latency, 2),
                estimated_cost_usd=response.estimated_cost_usd,
            )
            outcome = "escalated" if response.escalated else "answered"
            return response
        finally:
            self.logger.log(
                {
                    "request_id": request_id,
                    "outcome": outcome,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "estimated_cost_usd": response.estimated_cost_usd if response else 0,
                    "citation_count": len(response.citations) if response else 0,
                    "sensitive_data_detected": contains_sensitive_data(question),
                    "prompt_injection_detected": contains_prompt_injection(question),
                }
            )
