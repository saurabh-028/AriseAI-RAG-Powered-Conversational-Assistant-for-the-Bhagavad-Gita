"""verify_citations node tests -- pure Python, no LLM required."""
from agent.nodes import make_nodes
from retrieval import RetrievedDoc
from tests.fakes import FakeRetriever, ScriptedChatModel


def _verify_citations_node():
    # make_nodes only needs an object with .with_structured_output; verify_citations
    # itself never calls the LLM, so an empty script is fine here.
    nodes = make_nodes(ScriptedChatModel({}), FakeRetriever([]))
    return nodes["verify_citations"]


def test_valid_citation_survives():
    verify = _verify_citations_node()
    state = {
        "retrieved_docs": [RetrievedDoc(text="...", chapter=2, verse=47)],
        "citations": [{"chapter": 2, "verse": 47}],
    }
    result = verify(state)
    assert result["verified_citations"] == [{"chapter": 2, "verse": 47}]


def test_hallucinated_citation_is_stripped():
    """A citation for a real chapter:verse that was NOT retrieved this turn must be
    dropped -- this is the guard against the model citing a real-but-irrelevant verse."""
    verify = _verify_citations_node()
    state = {
        "retrieved_docs": [RetrievedDoc(text="...", chapter=2, verse=47)],
        "citations": [{"chapter": 2, "verse": 47}, {"chapter": 18, "verse": 66}],
    }
    result = verify(state)
    assert result["verified_citations"] == [{"chapter": 2, "verse": 47}]


def test_no_citations_returns_empty_list():
    verify = _verify_citations_node()
    state = {"retrieved_docs": [RetrievedDoc(text="...", chapter=2, verse=47)], "citations": []}
    assert verify(state)["verified_citations"] == []
