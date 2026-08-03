"""Test doubles for the agent graph -- let control-flow tests run with no API key."""
from retrieval import RetrievedDoc


class ScriptedChatModel:
    """Emulates `llm.with_structured_output(Schema).invoke(messages)` with a canned
    sequence of responses per schema type, so graph control flow (routing, retry
    counting) can be tested without a live LLM call."""

    def __init__(self, script: dict):
        self._script = {schema: list(responses) for schema, responses in script.items()}

    def with_structured_output(self, schema):
        # make_nodes binds all three schemas eagerly, so a test that only cares
        # about e.g. TriageResult must not KeyError for the schemas it never uses.
        queue = self._script.setdefault(schema, [])

        class _Bound:
            @staticmethod
            def invoke(_messages):
                if not queue:
                    raise AssertionError(f"ScriptedChatModel ran out of canned responses for {schema}")
                return queue.pop(0)

        return _Bound()


class FakeRetriever:
    """`responses` is a list of (doc, score) result-lists, one per successive call to
    search_with_score -- once exhausted, the last entry keeps repeating. This lets a test
    simulate e.g. a weak first retrieval followed by a good one after reformulation."""

    def __init__(self, responses: list[list[tuple[RetrievedDoc, float]]]):
        self._responses = list(responses)
        self.queries: list[str] = []

    def search_with_score(self, query: str, k: int = 4) -> list[tuple[RetrievedDoc, float]]:
        self.queries.append(query)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]

    def search(self, query: str, k: int = 4) -> list[RetrievedDoc]:
        return [doc for doc, _ in self.search_with_score(query, k)]
