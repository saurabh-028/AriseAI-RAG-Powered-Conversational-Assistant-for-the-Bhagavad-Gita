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
    def __init__(self, docs: list[RetrievedDoc]):
        self._docs = docs
        self.queries: list[str] = []

    def search(self, query: str, k: int = 4) -> list[RetrievedDoc]:
        self.queries.append(query)
        return self._docs
