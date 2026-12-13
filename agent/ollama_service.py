"""Ollama process control and cloud-provider model discovery.

Powers the Settings panel:
- real-time Ollama status (``ollama_status``)
- best-effort start of the local Ollama server (``start_ollama``)
- streaming model download with progress (``stream_pull``)
- a downloadable-model catalogue (``build_catalog``)
- API-key validation + model listing for OpenAI / Anthropic
  (``list_provider_models``)
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from typing import Any, AsyncGenerator

import httpx

from agent.llm import (
    OLLAMA_MODEL_SIZES_GB,
    OLLAMA_MODEL_TIERS,
    get_ollama_base_url,
    list_ollama_models,
)

logger = logging.getLogger(__name__)

# Anthropic requires a version header on every request.
_ANTHROPIC_VERSION = "2023-06-01"


# ── Ollama status / lifecycle ────────────────────────────────────────

async def ollama_status() -> dict[str, Any]:
    """Return real-time Ollama reachability."""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{get_ollama_base_url()}/api/tags", timeout=3)
            resp.raise_for_status()
        return {"running": True, "base_url": get_ollama_base_url()}
    except Exception:
        return {"running": False, "base_url": get_ollama_base_url()}


async def start_ollama() -> dict[str, Any]:
    """Best-effort start of the local ``ollama serve`` process.

    If Ollama is already running (or a service already owns the port), the
    spawn fails harmlessly and we still report success once it responds.
    """
    status = await ollama_status()
    if status["running"]:
        return {"started": True, "already_running": True}

    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return {
            "started": False,
            "error": "Ollama is not installed or not on PATH.",
        }
    except Exception as exc:  # pragma: no cover - platform dependent
        logger.warning("Failed to spawn 'ollama serve': %s", exc)

    # Poll until it responds (up to ~10s).
    for _ in range(20):
        await asyncio.sleep(0.5)
        if (await ollama_status())["running"]:
            return {"started": True, "already_running": False}

    return {"started": False, "error": "Ollama did not start in time."}


async def stream_pull(model: str) -> AsyncGenerator[str, None]:
    """Stream ``ollama pull`` progress as SSE ``data:`` lines.

    Relays Ollama's JSON progress objects (``status``, ``total``,
    ``completed``) and emits a final ``done`` / ``error`` event.
    """
    payload = {"name": model, "stream": True}
    try:
        # No read timeout (a multi-GB pull streams for a long time), but a
        # connect timeout, so a wrong URL fails fast instead of hanging.
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5)) as client:
            async with client.stream(
                "POST", f"{get_ollama_base_url()}/api/pull", json=payload
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    yield _sse({"type": "error", "message": body[:300]})
                    return
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in obj:
                        yield _sse({"type": "error", "message": obj["error"]})
                        return
                    yield _sse({
                        "type": "progress",
                        "status": obj.get("status", ""),
                        "total": obj.get("total", 0),
                        "completed": obj.get("completed", 0),
                    })
        yield _sse({"type": "done", "model": model})
    except Exception as exc:
        logger.warning("Ollama pull failed for %s: %s", model, exc)
        yield _sse({"type": "error", "message": str(exc)})


def _sse(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj)}\n\n"


async def build_catalog() -> list[dict[str, Any]]:
    """Return the known-model catalogue, flagging which are already downloaded."""
    from agent.llm import model_fits, recommended_model

    downloaded = {m["name"] for m in await list_ollama_models()}
    # Ollama lists an untagged pull as "name:latest".
    downloaded |= {name.removesuffix(":latest") for name in downloaded}
    recommended = recommended_model()
    catalog: list[dict[str, Any]] = []
    for tier, names in OLLAMA_MODEL_TIERS.items():
        for name in names:
            catalog.append({
                "name": name,
                "tier": tier,
                "provider": "Ollama (local)",
                "size_gb": OLLAMA_MODEL_SIZES_GB.get(name, 0.0),
                "downloaded": name in downloaded,
                # Whether it runs comfortably on this machine (None: unknown),
                # and whether it is the one NOVA suggests for it.
                "fits": model_fits(name),
                "recommended": name == recommended,
            })
    return catalog


# ── Cloud provider validation + model listing ────────────────────────

async def list_provider_models(provider: str, api_key: str | None) -> dict[str, Any]:
    """Validate an API key and list available chat models for the provider.

    If ``api_key`` is not provided, falls back to the key already stored
    for this provider (so a saved key can be re-tested without retyping it).

    Returns ``{"valid": bool, "models": [...], "error": str | None}``.
    """
    from agent import llm as llm_config

    provider = provider.lower()
    if not api_key:
        api_key = (
            llm_config.ANTHROPIC_API_KEY if provider == "anthropic"
            else llm_config.OPENAI_API_KEY if provider == "openai"
            else llm_config.GEMINI_API_KEY if provider == "gemini"
            else ""
        )
    if not api_key:
        return {"valid": False, "models": [], "error": "API key is required."}

    try:
        if provider == "openai":
            return await _list_openai_models(api_key)
        if provider == "anthropic":
            return await _list_anthropic_models(api_key)
        if provider == "gemini":
            return await _list_gemini_models(api_key)
        return {"valid": False, "models": [], "error": f"Unknown provider: {provider}"}
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        # Google answers a bad key with 400 (API_KEY_INVALID), not 401.
        bad_key = code in (401, 403) or (provider == "gemini" and code == 400)
        msg = "Invalid API key." if bad_key else f"HTTP {code}"
        return {"valid": False, "models": [], "error": msg}
    except Exception as exc:
        # Never the exception text: it can carry the request, and so the key.
        logger.warning("Listing %s models failed: %s", provider, type(exc).__name__)
        return {"valid": False, "models": [], "error": "Could not reach the provider."}


async def _list_openai_models(api_key: str) -> dict[str, Any]:
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

    models = []
    for m in data.get("data", []):
        mid = m.get("id", "")
        # Keep chat-capable models; drop embeddings/audio/image/moderation.
        if not (mid.startswith("gpt-") or mid.startswith("o1") or mid.startswith("o3")
                or mid.startswith("o4") or mid.startswith("chatgpt")):
            continue
        if any(x in mid for x in ("embedding", "audio", "realtime", "image",
                                  "tts", "whisper", "moderation", "transcribe")):
            continue
        models.append({"id": mid, "display_name": mid})

    models.sort(key=lambda x: x["id"], reverse=True)
    return {"valid": True, "models": models, "error": None}


async def _list_gemini_models(api_key: str) -> dict[str, Any]:
    from agent import llm as llm_config

    models: list[dict[str, str]] = []
    token = ""
    async with httpx.AsyncClient() as client:
        for _ in range(5):  # the list is paged; five pages is far more than it has
            resp = await client.get(
                f"{llm_config.GEMINI_BASE_URL}/v1beta/models",
                # In a header, never the query string: URLs end up in logs.
                headers={"x-goog-api-key": api_key},
                params={"pageSize": 200, **({"pageToken": token} if token else {})},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            for m in data.get("models", []):
                mid = str(m.get("name", "")).removeprefix("models/")
                if not mid.startswith("gemini-"):
                    continue
                if "generateContent" not in m.get("supportedGenerationMethods", []):
                    continue
                # Chat models only: no embeddings, speech, image or live-audio variants.
                if any(x in mid for x in ("embedding", "tts", "image", "audio", "live", "robotics", "computer-use")):
                    continue
                models.append({"id": mid, "display_name": m.get("displayName") or mid})
            token = data.get("nextPageToken", "")
            if not token:
                break

    models.sort(key=lambda x: x["id"], reverse=True)
    return {"valid": True, "models": models, "error": None}


async def _list_anthropic_models(api_key: str) -> dict[str, Any]:
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            "https://api.anthropic.com/v1/models",
            headers={
                "x-api-key": api_key,
                "anthropic-version": _ANTHROPIC_VERSION,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

    models = [
        {"id": m.get("id", ""), "display_name": m.get("display_name", m.get("id", ""))}
        for m in data.get("data", [])
        if m.get("id")
    ]
    return {"valid": True, "models": models, "error": None}
