"""LangGraph StateGraph wiring for the AriseAI agent.

START -> triage -> (decline -> END) | retrieve
retrieve -> grade_retrieval [code-only score check] -> generate      [if sufficient, or retry budget exhausted]
                                                     -> reformulate  [if insufficient and budget remains]
reformulate -> retrieve   [the only LLM call this loop costs -- and only on the rare weak-match path]
generate -> verify_citations -> END
"""
from langgraph.graph import END, StateGraph

import config
from agent.nodes import make_nodes
from agent.state import GitaAgentState


def route_after_triage(state: GitaAgentState) -> str:
    return "retrieve" if state.get("in_scope") else "decline"


def route_after_grade(state: GitaAgentState) -> str:
    exhausted = state.get("retry_count", 0) >= config.MAX_RETRIEVAL_RETRIES
    if state.get("retrieval_sufficient") or exhausted:
        return "generate"
    return "reformulate"


def build_graph(llm, retriever):
    nodes = make_nodes(llm, retriever)

    graph = StateGraph(GitaAgentState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.set_entry_point("triage")
    graph.add_conditional_edges("triage", route_after_triage, {"retrieve": "retrieve", "decline": "decline"})
    graph.add_edge("decline", END)
    graph.add_edge("retrieve", "grade_retrieval")
    graph.add_conditional_edges(
        "grade_retrieval", route_after_grade, {"generate": "generate", "reformulate": "reformulate"}
    )
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("generate", "verify_citations")
    graph.add_edge("verify_citations", END)

    return graph.compile()


def run(query: str, llm, retriever) -> GitaAgentState:
    app = build_graph(llm, retriever)
    return app.invoke({"query": query, "retry_count": 0})
