"""Keyword search and rank fusion for the knowledge base."""

from __future__ import annotations

import pytest

from memory.rag.keyword import BM25Index, reciprocal_rank_fusion, tokenize


def test_tokenize_folds_accents_and_drops_stopwords():
    assert tokenize("¿Cuál es la Política de Devoluciones?") == ["politica", "devoluciones"]


def test_exact_identifier_ranks_first():
    index = BM25Index(
        ["a", "b", "c"],
        [
            "Our refund policy allows returns within 30 days.",
            "Invoice INV-20931 was paid on 3 March.",
            "Invoices are sent monthly to every customer.",
        ],
    )
    assert index.search("INV-20931")[0][0] == "b"


def test_no_matching_terms_returns_nothing():
    assert BM25Index(["a"], ["hello world"]).search("zebra") == []


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "q"]])
    assert fused[0] == "y"
    assert set(fused) == {"x", "y", "z", "q"}


@pytest.mark.asyncio
async def test_hybrid_search_finds_keyword_only_hits(tmp_path):
    """A chunk the embedding misses still comes back through BM25."""
    from memory.rag.store import ChromaVectorStore

    class FakeEmbeddings:
        # Every text gets the same vector except the query, which is far from
        # all of them: the vector side returns nothing under the threshold.
        async def aembed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        async def aembed_query(self, text):
            return [0.0, 1.0]

    store = ChromaVectorStore(persist_dir=str(tmp_path / "chroma"))
    store._embeddings = FakeEmbeddings()
    await store.add_documents(
        ["The serial number is ZX-4410.", "Shipping takes five days."],
        [{"document_name": "manual.pdf", "page": 4}, {"document_name": "faq.md"}],
        ["d1", "d2"],
    )
    hits = await store.hybrid_search("ZX-4410", k=3)
    assert [h["id"] for h in hits] == ["d1"]
    assert hits[0]["metadata"]["page"] == 4


def test_min_coverage_drops_single_common_word_matches():
    index = BM25Index(["a", "b"], ["hola equipo, el informe", "estado de la factura INV-20931"])
    assert index.search("hola qué tal", min_coverage=0.5) == []
    assert [d for d, _ in index.search("estado de INV-20931", min_coverage=0.5)] == ["b"]
