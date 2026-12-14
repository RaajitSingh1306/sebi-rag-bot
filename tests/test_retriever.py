"""Hermetic offline tests for HybridRetriever and clause/heading-aware PDF chunking."""
import pytest
from backend.retriever import HybridRetriever
from scripts.ingest_docs import _word_safe_tail, chunk_document_pages, split_text_into_chunks


@pytest.fixture()
def retriever(fixture_chunks):
    return HybridRetriever(all_chunks=fixture_chunks)


def test_retrieve_returns_five_results(retriever):
    results = retriever.retrieve("SEBI minimum public shareholding", k=5)
    assert isinstance(results, list)
    assert len(results) == 5
    for r in results:
        assert "text" in r
        assert "source" in r
        assert "rerank_score" in r


def test_rerank_scores_are_sorted(retriever):
    results = retriever.retrieve("SEBI LODR Regulation 38", k=5)
    assert len(results) > 0
    scores = [r["rerank_score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_regulatory_keyword_retrieval(retriever):
    results = retriever.retrieve("SEBI LODR Regulation 38 public shareholding", k=5)
    assert len(results) > 0
    combined_text = " ".join(r["text"].lower() for r in results)
    assert "25 per cent" in combined_text and "shareholding" in combined_text


def test_word_safe_tail():
    text = "Regulation 38: Minimum Public Shareholding"
    tail = _word_safe_tail(text, 20)
    assert not tail.startswith("inimum")
    assert tail == "Public Shareholding"


def test_split_text_into_chunks_no_broken_words():
    text = (
        "Regulation 38 specifies Minimum Public Shareholding. "
        "Every listed company shall maintain at least 25 percent public shareholding."
    )
    chunks = split_text_into_chunks(text, chunk_size=60, chunk_overlap=25)
    assert len(chunks) >= 2
    for c in chunks:
        words = c.split()
        assert words[0] not in ["ulation", "inimum", "pecifies", "hareholding"]


def test_rag04_lodr_board_composition_chunking_and_retrieval(retriever):
    """RAG-04 regression test: LODR Reg 17 / 62D board composition must never slice
    'not less than fifty per cent.' away from 'comprise of non-executive directors',
    which previously caused the '100% non-executive' hallucination.
    """
    lodr_p114_lines = [
        "(6) The provisions as specified in regulations 62F, 62G, 62H and 62I shall not be applicable during insolvency.",
        "(7) Notwithstanding the provisions of this chapter, the provisions of Companies Act, 2013 shall continue to apply.",
        "Board of Directors",
        "62D. (1) The composition of board of directors of a HVDLE shall be as follows:",
        "(a) board of directors shall have an optimum combination of executive and non-executive directors with at least one woman director and not less than fifty per cent. of the board of directors shall comprise of non-executive directors;",
        "(b) where the chairperson of the board of directors is a non-executive director, at least one-third of the board of directors shall comprise of independent directors and where the listed entity does not have a regular non-executive chairperson, at least half of the board of directors shall comprise of independent directors:",
    ]
    pages = [{"page_num": 114, "lines": lodr_p114_lines, "text": "\n".join(lodr_p114_lines), "source": "sebi_lodr_2015.pdf"}]
    doc_chunks = chunk_document_pages(pages, "sebi_lodr_2015.pdf", chunk_size=720, chunk_overlap=110)

    board_chunks = [c["text"] for c in doc_chunks if "comprise of non-executive directors" in c["text"].lower()]
    assert len(board_chunks) >= 1
    for bc in board_chunks:
        assert "[SEBI LODR | Regulation 62D: Board of Directors]" in bc
        assert "not less than fifty per cent" in bc.lower()

    # Also check retrieval for RAG-04 query
    q = (
        "Under SEBI LODR, what share of the board must be non-executive directors, "
        "and how many independent directors are needed when the chairperson is non-executive?"
    )
    hits = retriever.retrieve(q, k=5)
    assert len(hits) > 0
    top_text = hits[0]["text"].lower()
    assert "not less than fifty per cent" in top_text
    assert "one-third" in top_text
