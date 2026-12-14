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


def test_min_coverage_drops_single_common_word_matches():
    index = BM25Index(["a", "b"], ["hola equipo, el informe", "estado de la factura INV-20931"])
    assert index.search("hola qué tal", min_coverage=0.5) == []
    assert [d for d, _ in index.search("estado de INV-20931", min_coverage=0.5)] == ["b"]
