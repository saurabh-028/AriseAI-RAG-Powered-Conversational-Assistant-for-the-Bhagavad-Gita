"""Graph control-flow tests: routing, retry budget, decline path.

Uses ScriptedChatModel/FakeRetriever so the whole agentic loop is exercised
deterministically with no live LLM call and no API key required.
"""
from agent.graph import build_graph
from agent.nodes import CitationOut, GenerateResult, GradeResult, TriageResult
from retrieval import RetrievedDoc
from tests.fakes import FakeRetriever, ScriptedChatModel

DOC = RetrievedDoc(text="[2:47] some verse text", chapter=2, verse=47)


def test_off_scope_query_declines_without_retrieval():
    llm = ScriptedChatModel({TriageResult: [TriageResult(corrected_query="what's 2+2?", in_scope=False)]})
    retriever = FakeRetriever([DOC])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "what's 2+2?", "retry_count": 0})

    assert retriever.queries == []
    assert "AriseAI" in result["answer"]
    assert result["verified_citations"] == []


def test_sufficient_on_first_pass_generates_once():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="How to overcome fear?", in_scope=True)],
            GradeResult: [GradeResult(sufficient=True)],
            GenerateResult: [
                GenerateResult(answer="Act without attachment to results.", citations=[CitationOut(chapter=2, verse=47)])
            ],
        }
    )
    retriever = FakeRetriever([DOC])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "how to overcome fear", "retry_count": 0})

    assert len(retriever.queries) == 1
    assert result["confidence"] == "normal"
    assert result["verified_citations"] == [{"chapter": 2, "verse": 47}]


def test_reformulation_retries_then_succeeds():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="What about the mind?", in_scope=True)],
            GradeResult: [
                GradeResult(sufficient=False, reformulated_query="controlling the mind Bhagavad Gita"),
                GradeResult(sufficient=True),
            ],
            GenerateResult: [GenerateResult(answer="...", citations=[CitationOut(chapter=2, verse=47)])],
        }
    )
    retriever = FakeRetriever([DOC])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "what about the mind", "retry_count": 0})

    assert len(retriever.queries) == 2
    assert retriever.queries[1] == "controlling the mind Bhagavad Gita"
    assert result["confidence"] == "normal"


def test_exhausted_retry_budget_produces_low_confidence_answer():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="obscure question", in_scope=True)],
            GradeResult: [
                GradeResult(sufficient=False, reformulated_query="q2"),
                GradeResult(sufficient=False, reformulated_query="q3"),
            ],
            GenerateResult: [GenerateResult(answer="best effort", citations=[])],
        }
    )
    retriever = FakeRetriever([DOC])

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "obscure question", "retry_count": 0})

    assert len(retriever.queries) == 2  # initial + 1 reformulated retry, then budget (2) is hit
    assert result["confidence"] == "low"
    assert "best-effort" in result["answer"]


def test_citation_not_in_retrieved_docs_is_stripped_end_to_end():
    llm = ScriptedChatModel(
        {
            TriageResult: [TriageResult(corrected_query="q", in_scope=True)],
            GradeResult: [GradeResult(sufficient=True)],
            GenerateResult: [
                GenerateResult(
                    answer="...",
                    citations=[CitationOut(chapter=2, verse=47), CitationOut(chapter=18, verse=66)],
                )
            ],
        }
    )
    retriever = FakeRetriever([DOC])  # only 2:47 was actually retrieved

    app = build_graph(llm, retriever)
    result = app.invoke({"query": "q", "retry_count": 0})

    assert result["verified_citations"] == [{"chapter": 2, "verse": 47}]
