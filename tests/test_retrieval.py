"""Retrieval tests -- exercise the real FAISS index, no LLM/API key required."""
import config
from retrieval import GitaRetriever, parse_chapter_verse


def test_parse_chapter_verse_variants():
    assert parse_chapter_verse("What does chapter 2 verse 47 say?") == (2, 47)
    assert parse_chapter_verse("Explain Chapter  9   Verse 5") == (9, 5)
    assert parse_chapter_verse("How to overcome fear?") is None


def test_direct_lookup_returns_exact_verse():
    retriever = GitaRetriever()
    docs = retriever.direct_lookup(2, 47)
    assert len(docs) == 1
    assert (docs[0].chapter, docs[0].verse) == (2, 47)
    assert "2.47" in docs[0].text


def test_direct_lookup_missing_verse_returns_empty():
    retriever = GitaRetriever()
    assert retriever.direct_lookup(99, 1) == []


def test_search_routes_explicit_reference_to_direct_lookup():
    retriever = GitaRetriever()
    docs = retriever.search("What does chapter 2 verse 47 say?")
    assert len(docs) == 1
    assert (docs[0].chapter, docs[0].verse) == (2, 47)


def test_search_falls_back_to_similarity_search():
    retriever = GitaRetriever()
    docs = retriever.search("How to overcome fear and uncertainty in life?", k=3)
    assert len(docs) == 3
    for d in docs:
        assert isinstance(d.chapter, int) and isinstance(d.verse, int)
        assert len(d.text) > 0


def test_search_with_score_direct_lookup_is_a_perfect_score():
    retriever = GitaRetriever()
    results = retriever.search_with_score("chapter 2 verse 47")
    assert len(results) == 1
    doc, score = results[0]
    assert (doc.chapter, doc.verse) == (2, 47)
    assert score == 0.0


def test_search_with_score_similarity_search_returns_ascending_scores():
    retriever = GitaRetriever()
    results = retriever.search_with_score("How to overcome fear and uncertainty in life?", k=4)
    scores = [score for _, score in results]
    assert scores == sorted(scores)  # nearest match first
    assert all(isinstance(s, float) for s in scores)


def test_sanity_check_rejects_dimension_mismatch(monkeypatch):
    monkeypatch.setattr(config, "EMBED_DIM", 999)
    try:
        GitaRetriever()
        assert False, "expected a RuntimeError on embedding dimension mismatch"
    except RuntimeError as e:
        assert "dimension" in str(e)
