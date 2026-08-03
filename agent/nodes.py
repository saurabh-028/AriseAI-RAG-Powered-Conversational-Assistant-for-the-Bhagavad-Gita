"""LangGraph node functions for the AriseAI agent.

Each node is a plain function of (state) -> partial state update. `make_nodes`
binds an LLM and retriever into closures so the graph wiring in graph.py stays
free of any provider-specific setup.
"""
import logging

from pydantic import BaseModel

import config
from agent import prompts
from agent.state import GitaAgentState
from retrieval import GitaRetriever, RetrievedDoc

log = logging.getLogger(__name__)


class TriageResult(BaseModel):
    corrected_query: str
    in_scope: bool


class ReformulateResult(BaseModel):
    reformulated_query: str


class CitationOut(BaseModel):
    chapter: int
    verse: int


class GenerateResult(BaseModel):
    answer: str
    citations: list[CitationOut]


def _format_docs(docs: list[RetrievedDoc]) -> str:
    return "\n\n".join(f"[{d.chapter}:{d.verse}] {d.text}" for d in docs)


def make_nodes(llm, retriever: GitaRetriever) -> dict:
    triage_llm = llm.with_structured_output(TriageResult)
    reformulate_llm = llm.with_structured_output(ReformulateResult)
    generate_llm = llm.with_structured_output(GenerateResult)

    def triage(state: GitaAgentState) -> dict:
        result = triage_llm.invoke(
            [("system", prompts.TRIAGE_SYSTEM), ("human", state["query"])]
        )
        return {"corrected_query": result.corrected_query, "in_scope": result.in_scope}

    def decline(state: GitaAgentState) -> dict:
        return {
            "answer": prompts.DECLINE_TEMPLATE.format(query=state["query"]),
            "citations": [],
            "verified_citations": [],
            "confidence": "normal",
        }

    def retrieve(state: GitaAgentState) -> dict:
        query = state.get("reformulated_query") or state["corrected_query"]
        results = retriever.search_with_score(query, k=config.RETRIEVAL_K)
        docs = [doc for doc, _ in results]
        best_score = min((score for _, score in results), default=float("inf"))
        return {"retrieved_docs": docs, "best_score": best_score, "reformulated_query": None}

    def grade_retrieval(state: GitaAgentState) -> dict:
        """No LLM call: a FAISS score threshold does this cheaply and, for this corpus,
        just as reliably (see config.RETRIEVAL_SCORE_THRESHOLD for the calibration)."""
        sufficient = state.get("best_score", float("inf")) <= config.RETRIEVAL_SCORE_THRESHOLD
        retry_count = state.get("retry_count", 0)
        return {
            "retrieval_sufficient": sufficient,
            "retry_count": retry_count if sufficient else retry_count + 1,
        }

    def reformulate(state: GitaAgentState) -> dict:
        """Only reached when grade_retrieval flags a weak match -- the one LLM call this
        loop costs is spent exclusively on the rare case that actually needs it."""
        result = reformulate_llm.invoke(
            [
                ("system", prompts.REFORMULATE_SYSTEM),
                ("human", state["corrected_query"]),
            ]
        )
        return {"reformulated_query": result.reformulated_query}

    def generate(state: GitaAgentState) -> dict:
        context = _format_docs(state["retrieved_docs"])
        low_confidence = (
            not state.get("retrieval_sufficient", True)
            and state.get("retry_count", 0) >= config.MAX_RETRIEVAL_RETRIES
        )
        result = generate_llm.invoke(
            [
                ("system", prompts.GENERATE_SYSTEM),
                ("human", f"Question: {state['corrected_query']}\n\nRetrieved passages:\n{context}"),
            ]
        )
        answer = result.answer + (prompts.LOW_CONFIDENCE_NOTE if low_confidence else "")
        citations = [{"chapter": c.chapter, "verse": c.verse} for c in result.citations]
        return {
            "answer": answer,
            "citations": citations,
            "confidence": "low" if low_confidence else "normal",
        }

    def verify_citations(state: GitaAgentState) -> dict:
        retrieved_keys = {(d.chapter, d.verse) for d in state["retrieved_docs"]}
        citations = state.get("citations", [])
        verified = [c for c in citations if (c["chapter"], c["verse"]) in retrieved_keys]
        dropped = len(citations) - len(verified)
        if dropped:
            log.warning("Dropped %d citation(s) not present among this turn's retrieved passages", dropped)
        return {"verified_citations": verified}

    return {
        "triage": triage,
        "decline": decline,
        "retrieve": retrieve,
        "grade_retrieval": grade_retrieval,
        "reformulate": reformulate,
        "generate": generate,
        "verify_citations": verify_citations,
    }
