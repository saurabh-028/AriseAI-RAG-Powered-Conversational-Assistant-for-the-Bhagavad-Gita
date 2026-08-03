"""Graph control-flow tests: routing, retry budget, decline path.

Uses ScriptedChatModel/FakeRetriever so the whole agentic loop is exercised
deterministically with no live LLM call and no API key required.

Retrieval "sufficiency" is a code-only FAISS score threshold (see
config.RETRIEVAL_SCORE_THRESHOLD), not an LLM judgment -- so these tests
simulate weak vs. strong matches via the score returned by FakeRetriever,
and only check that the ReformulateResult schema is invoked on the rare
weak-match path.
"""
import config
from agent.graph import build_graph
from agent.nodes import CitationOut, GenerateResult, ReformulateResult, TriageResult
from retrieval import RetrievedDoc
from tests.fakes import FakeRetriever, ScriptedChatModel

DOC = RetrievedDoc(text="[2:47] some verse text", chapter=2, verse=47)
GOOD_SCORE = config.RETRIEVAL_SCORE_THRESHOLD - 0.5
BAD_SCORE = config.RETRIEVAL_SCORE_THRESHOLD + 0.5


def test_off_scope_query_declines_without_retrieval():
    llm = ScriptedChatModel({TriageResult: [TriageResult(corrected_query="what's 2+2?", in_scope=False)]})
    retriever = FakeRetriever([[(DOC, GOOD_SCORE)]])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "what's 2+2?", "retry_count": 0})

    assert retriever.queries == []
    assert "AriseAI" in result["answer"]
    assert result["verified_citations"] == []


def test_sufficient_on_first_pass_generates_without_reformulating():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="How to overcome fear?", in_scope=True)],
            GenerateResult: [
                GenerateResult(answer="Act without attachment to results.", citations=[CitationOut(chapter=2, verse=47)])
            ],
        }
    )
    retriever = FakeRetriever([[(DOC, GOOD_SCORE)]])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "how to overcome fear", "retry_count": 0})

    assert len(retriever.queries) == 1  # no reformulate call needed -> no second retrieval
    assert result["confidence"] == "normal"
    assert result["verified_citations"] == [{"chapter": 2, "verse": 47}]


def test_weak_match_reformulates_then_succeeds():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="What about the mind?", in_scope=True)],
            ReformulateResult: [ReformulateResult(reformulated_query="controlling the mind Bhagavad Gita")],
            GenerateResult: [GenerateResult(answer="...", citations=[CitationOut(chapter=2, verse=47)])],
        }
    )
    retriever = FakeRetriever([[(DOC, BAD_SCORE)], [(DOC, GOOD_SCORE)]])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "what about the mind", "retry_count": 0})

    assert len(retriever.queries) == 2
    assert retriever.queries[1] == "controlling the mind Bhagavad Gita"
    assert result["confidence"] == "normal"


def test_exhausted_retry_budget_produces_low_confidence_answer():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="obscure question", in_scope=True)],
            ReformulateResult: [
                ReformulateResult(reformulated_query="q2"),
                ReformulateResult(reformulated_query="q3"),
            ],
            GenerateResult: [GenerateResult(answer="best effort", citations=[])],
        }
    )
    retriever = FakeRetriever([[(DOC, BAD_SCORE)]])  # every attempt stays weak

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "obscure question", "retry_count": 0})

    assert len(retriever.queries) == 2  # initial + 1 reformulated retry, then budget (2) is hit
    assert result["confidence"] == "low"
    assert "best-effort" in result["answer"]


def test_citation_not_in_retrieved_docs_is_stripped_end_to_end():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="q", in_scope=True)],
            GenerateResult: [
                GenerateResult(
                    answer="...",
                    citations=[CitationOut(chapter=2, verse=47), CitationOut(chapter=18, verse=66)],
                )
            ],
        }
    )
    retriever = FakeRetriever([[(DOC, GOOD_SCORE)]])  # only 2:47 was actually retrieved

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "q", "retry_count": 0})

    assert result["verified_citations"] == [{"chapter": 2, "verse": 47}]
