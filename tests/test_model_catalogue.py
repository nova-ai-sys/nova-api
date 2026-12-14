"""The Ollama catalogue and the model NOVA suggests for a machine. No model is called."""

from __future__ import annotations

import pytest

from agent import llm, ollama_service


def test_every_catalogue_model_has_a_size_and_one_tier():
    names = [n for tier in llm.OLLAMA_MODEL_TIERS.values() for n in tier]
    assert len(names) == len(set(names))
    assert set(names) == set(llm.OLLAMA_MODEL_SIZES_GB)
    assert all(size > 0 for size in llm.OLLAMA_MODEL_SIZES_GB.values())


def test_tiers_are_ordered_by_size():
    for tier in llm.OLLAMA_MODEL_TIERS.values():
        sizes = [llm.OLLAMA_MODEL_SIZES_GB[n] for n in tier]
        assert sizes == sorted(sizes)


@pytest.mark.parametrize("memory, expected", [
    (4, "qwen3:1.7b"), (8, "qwen3:4b"), (16, "qwen3:8b"), (15.6, "qwen3:8b"),
    (24, "qwen3:14b"), (23.4, "qwen3:14b"), (36, "qwen3:14b"), (64, "qwen3:30b"),
])
def test_the_suggested_model_follows_the_machine(memory, expected):
    assert llm.recommended_model(memory) == expected


@pytest.mark.parametrize("memory", [4, 8, 16, 24, 32, 48, 64, 128])
def test_the_suggested_model_always_fits_and_is_in_the_catalogue(memory):
    name = llm.recommended_model(memory)
    assert name in llm.OLLAMA_MODEL_SIZES_GB
    assert llm.model_fits(name, memory) is True


def test_a_model_too_large_for_the_machine_does_not_fit():
    assert llm.model_fits("qwen3.8:27b", 24) is False
    assert llm.model_fits("gpt-oss:20b", 24) is True
    assert llm.model_fits("qwen3:14b", 16) is False
    assert llm.model_fits("not-in-the-catalogue", 64) is None


def test_unknown_memory_falls_back_to_a_safe_default(monkeypatch):
    monkeypatch.setattr(llm, "total_memory_gb", lambda: None)
    assert llm.recommended_model() == "qwen3:8b"
    assert llm.model_fits("qwen3:8b") is None


@pytest.mark.asyncio
async def test_catalogue_marks_downloaded_fitting_and_suggested_models(monkeypatch):
    async def fake_models():
        return [{"name": "qwen3:14b"}, {"name": "gemma4:latest"}]

    monkeypatch.setattr(ollama_service, "list_ollama_models", fake_models)
    monkeypatch.setattr(llm, "total_memory_gb", lambda: 24.0)
    catalog = {m["name"]: m for m in await ollama_service.build_catalog()}
    assert catalog["qwen3:14b"] == {
        "name": "qwen3:14b", "tier": "intermediate", "provider": "Ollama (local)",
        "size_gb": 9.3, "downloaded": True, "fits": True, "recommended": True,
    }
    assert catalog["gemma4"]["downloaded"] is True
    assert catalog["llama3.3:70b"]["fits"] is False and not catalog["llama3.3:70b"]["downloaded"]
    assert [m["name"] for m in catalog.values() if m["recommended"]] == ["qwen3:14b"]
