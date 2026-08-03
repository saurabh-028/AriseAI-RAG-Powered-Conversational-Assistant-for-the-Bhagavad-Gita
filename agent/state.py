"""LangGraph state schema for the AriseAI agent."""
from typing import TypedDict

from retrieval import RetrievedDoc


class Citation(TypedDict):
    chapter: int
    verse: int


class GitaAgentState(TypedDict, total=False):
    query: str
    corrected_query: str
    in_scope: bool
    retrieved_docs: list[RetrievedDoc]
    best_score: float
    retrieval_sufficient: bool
    reformulated_query: str | None
    retry_count: int
    answer: str
    citations: list[Citation]
    verified_citations: list[Citation]
    confidence: str  # "normal" | "low"
