"""A new Ollama URL from Settings reaches every caller, not just the chat model."""

from __future__ import annotations

import httpx
import pytest

from agent import llm, ollama_service


@pytest.mark.asyncio
async def test_status_uses_the_url_set_at_runtime(monkeypatch):
    monkeypatch.setattr(llm, "OLLAMA_BASE_URL", "http://other-host:11434")
    seen = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, timeout=None):
            seen.append(url)
            return httpx.Response(200, json={"models": []})

    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", lambda *a, **kw: FakeClient())
    status = await ollama_service.ollama_status()
    assert seen == ["http://other-host:11434/api/tags"]
    assert status["base_url"] == "http://other-host:11434"


def test_embeddings_follow_a_url_change(monkeypatch, tmp_path):
    from memory.rag.store import ChromaVectorStore

    monkeypatch.setattr(llm, "OLLAMA_BASE_URL", "http://first:11434")
    store = ChromaVectorStore(persist_dir=str(tmp_path / "chroma"))
    assert store._current_embeddings().base_url == "http://first:11434"

    monkeypatch.setattr(llm, "OLLAMA_BASE_URL", "http://second:11434")
    assert store._current_embeddings().base_url == "http://second:11434"
