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


class GradeResult(BaseModel):
    sufficient: bool
    reformulated_query: str | None = None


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
    grade_llm = llm.with_structured_output(GradeResult)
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
        docs = retriever.search(query, k=config.RETRIEVAL_K)
        return {"retrieved_docs": docs, "reformulated_query": None}

    def grade_and_reformulate(state: GitaAgentState) -> dict:
        context = _format_docs(state["retrieved_docs"])
        result = grade_llm.invoke(
            [
                ("system", prompts.GRADE_SYSTEM),
                ("human", f"Question: {state['corrected_query']}\n\nRetrieved passages:\n{context}"),
            ]
        )
        retry_count = state.get("retry_count", 0)
        update = {
            "retrieval_sufficient": result.sufficient,
            "retry_count": retry_count if result.sufficient else retry_count + 1,
        }
        if not result.sufficient and result.reformulated_query:
            update["reformulated_query"] = result.reformulated_query
        return update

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
        "grade_and_reformulate": grade_and_reformulate,
        "generate": generate,
        "verify_citations": verify_citations,
    }
