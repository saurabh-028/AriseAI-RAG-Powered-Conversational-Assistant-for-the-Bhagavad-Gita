"""FAISS-backed verse retriever with a startup embedding sanity check.

Note: langchain-community's FAISS wrapper is deprecated/"sunset" upstream
(see https://github.com/langchain-ai/langchain-community/issues/674), but its
proposed standalone replacement (`langchain-faiss` on PyPI) is currently an
empty placeholder package with no working exports. langchain-community's
FAISS remains the only functional option as of this writing; revisit if/when
a real standalone package ships.
"""
import re
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import config

_CHAPTER_VERSE_RE = re.compile(r"chapter\s*(\d+)\D{1,10}verse\s*(\d+)", re.IGNORECASE)


@dataclass
class RetrievedDoc:
    text: str
    chapter: int
    verse: int


def parse_chapter_verse(text: str) -> tuple[int, int] | None:
    """Detect an explicit 'chapter X verse Y' reference for direct lookup."""
    match = _CHAPTER_VERSE_RE.search(text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


class GitaRetriever:
    def __init__(self, index_path: str = config.INDEX_PATH, embed_model_name: str = config.EMBED_MODEL_NAME):
        self._embeddings = HuggingFaceEmbeddings(model_name=embed_model_name)
        self._vectorstore = FAISS.load_local(
            index_path, self._embeddings, allow_dangerous_deserialization=True
        )
        self._sanity_check()
        # FAISS's own `filter=` kwarg only filters within the top `fetch_k`
        # vector-similarity candidates, so an exact (chapter, verse) can be
        # missed if it isn't a close embedding match to the query text. Build
        # a direct index instead for exact lookups.
        self._by_chapter_verse = {
            (doc.metadata["chapter"], doc.metadata["verse"]): doc
            for doc in self._vectorstore.docstore._dict.values()
        }

    def _sanity_check(self) -> None:
        dim = self._vectorstore.index.d
        if dim != config.EMBED_DIM:
            raise RuntimeError(
                f"FAISS index dimension {dim} does not match the configured "
                f"embedding dimension {config.EMBED_DIM} for {config.EMBED_MODEL_NAME}. "
                "The index is stale for the current embedding model -- rebuild it "
                "with `python data_prep/build_index.py`."
            )

    @staticmethod
    def _to_docs(results) -> list[RetrievedDoc]:
        return [
            RetrievedDoc(text=d.page_content, chapter=d.metadata["chapter"], verse=d.metadata["verse"])
            for d in results
        ]

    def direct_lookup(self, chapter: int, verse: int) -> list[RetrievedDoc]:
        doc = self._by_chapter_verse.get((chapter, verse))
        return self._to_docs([doc]) if doc else []

    def search(self, query: str, k: int = config.RETRIEVAL_K) -> list[RetrievedDoc]:
        return [doc for doc, _ in self.search_with_score(query, k)]

    def search_with_score(self, query: str, k: int = config.RETRIEVAL_K) -> list[tuple[RetrievedDoc, float]]:
        """Like `search`, but also returns each doc's FAISS L2 distance (lower = closer),
        so callers can cheaply judge match quality without an LLM call."""
        direct = parse_chapter_verse(query)
        if direct:
            docs = self.direct_lookup(*direct)
            if docs:
                return [(docs[0], 0.0)]  # exact chapter:verse match -- treat as a perfect score
        results = self._vectorstore.similarity_search_with_score(query, k=k)
        return [
            (RetrievedDoc(text=d.page_content, chapter=d.metadata["chapter"], verse=d.metadata["verse"]), float(score))
            for d, score in results
        ]
