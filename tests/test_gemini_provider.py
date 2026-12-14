"""Gemini as a model provider. Nothing here calls Google."""

from __future__ import annotations

import httpx
import pytest

from agent import llm, ollama_service


@pytest.fixture
def clean(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_SETTINGS_PATH", tmp_path / "settings.json")
    for name in ("PROVIDER", "MODEL_NAME", "GEMINI_API_KEY", "llm"):
        monkeypatch.setattr(llm, name, getattr(llm, name))
    return tmp_path / "settings.json"


def test_gemini_is_built_with_the_key_and_the_pinned_endpoint(clean):
    assert llm.reinitialize_llm(provider="gemini", model_name="gemini-2.5-flash", gemini_api_key="AIza-test-key-0123456789")
    model = llm.get_llm()
    assert type(model).__name__ == "ChatGoogleGenerativeAI"
    assert model.model.endswith("gemini-2.5-flash")
    assert hasattr(model, "bind_tools")
    saved = clean.read_text()
    # Saved, but encrypted: the key itself never reaches the file.
    assert '"provider": "gemini"' in saved and '"gemini_api_key": "enc:v1:' in saved
    assert "AIza-test-key-0123456789" not in saved


def test_gemini_without_a_key_changes_nothing(clean, monkeypatch):
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "")
    before = (llm.PROVIDER, llm.MODEL_NAME)
    assert llm.reinitialize_llm(provider="gemini", model_name="gemini-2.5-flash") is False
    assert (llm.PROVIDER, llm.MODEL_NAME) == before and not clean.exists()


def test_settings_never_return_the_key_itself(clean, monkeypatch):
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "AIzaSyD-secret-secret-secret-9876")
    settings = llm.get_settings()
    assert settings["gemini_key_set"] is True
    assert settings["gemini_key_masked"] == "AIzaSy...9876"
    assert "AIzaSyD-secret-secret-secret-9876" not in str(settings)


class _Reply:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body = status, body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("GET", "https://generativelanguage.googleapis.com/v1beta/models")
            raise httpx.HTTPStatusError("bad", request=request, response=httpx.Response(self.status_code, request=request))


def _client(replies: list[_Reply], seen: list[dict]):
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, headers=None, params=None, timeout=None):
            seen.append({"url": url, "headers": headers or {}, "params": params or {}})
            return replies.pop(0)

    return Client


@pytest.mark.asyncio
async def test_listing_keeps_chat_models_and_sends_the_key_in_a_header(monkeypatch):
    seen: list[dict] = []
    pages = [
        _Reply(200, {"models": [
            {"name": "models/gemini-2.5-flash", "displayName": "Gemini 2.5 Flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-2.5-flash-preview-tts", "supportedGenerationMethods": ["generateContent"]},
        ], "nextPageToken": "p2"}),
        _Reply(200, {"models": [
            {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/imagen-4", "supportedGenerationMethods": ["predict"]},
        ]}),
    ]
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", _client(pages, seen))
    result = await ollama_service.list_provider_models("gemini", "the-key")
    assert result["valid"] is True
    assert [m["id"] for m in result["models"]] == ["gemini-2.5-pro", "gemini-2.5-flash"]
    assert result["models"][1]["display_name"] == "Gemini 2.5 Flash"
    assert len(seen) == 2 and seen[1]["params"]["pageToken"] == "p2"
    for call in seen:
        assert call["headers"]["x-goog-api-key"] == "the-key"
        assert "the-key" not in call["url"] and "key" not in call["params"]


@pytest.mark.asyncio
async def test_a_rejected_key_is_reported_as_invalid_without_echoing_it(monkeypatch):
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", _client([_Reply(400, {})], []))
    result = await ollama_service.list_provider_models("gemini", "wrong-key")
    assert result == {"valid": False, "models": [], "error": "Invalid API key."}


@pytest.mark.asyncio
async def test_a_network_failure_does_not_leak_the_key(monkeypatch):
    class Boom:
        async def __aenter__(self):
            raise httpx.ConnectError("cannot connect with header x-goog-api-key: wrong-key")

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", Boom)
    result = await ollama_service.list_provider_models("gemini", "wrong-key")
    assert result["valid"] is False and "wrong-key" not in result["error"]


@pytest.mark.asyncio
async def test_the_stored_key_is_used_when_none_is_typed(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "stored-key")
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", _client([_Reply(200, {"models": []})], seen))
    assert (await ollama_service.list_provider_models("gemini", None))["valid"] is True
    assert seen[0]["headers"]["x-goog-api-key"] == "stored-key"


def test_cloud_models_stream_and_reasoning_off_asks_gemini_not_to_think(clean, monkeypatch):
    monkeypatch.setattr(llm, "REASONING", False)
    assert llm.reinitialize_llm(provider="gemini", model_name="gemini-3.5-flash", gemini_api_key="AIza-test-key-0123456789")
    model = llm.get_llm()
    assert model.streaming is True and model.thinking_budget == 0
    monkeypatch.setattr(llm, "REASONING", None)
    assert llm.reinitialize_llm()
    assert llm.get_llm().thinking_budget is None


@pytest.mark.asyncio
async def test_tokens_that_arrive_as_content_blocks_reach_the_chat_as_text():
    import asyncio

    from api.routes import _TokenStreamHandler

    queue: asyncio.Queue = asyncio.Queue()
    handler = _TokenStreamHandler(queue)
    await handler.on_llm_new_token([{"type": "text", "text": "Hola "}])
    await handler.on_llm_new_token([{"type": "thinking", "thinking": "hmm"}])
    await handler.on_llm_new_token("mundo")
    await handler.on_llm_new_token([])
    assert handler.partial_text == "Hola mundo" and queue.qsize() == 2
