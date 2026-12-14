"""LLM client initialisation for NOVA.

Exposes a module-level ``llm`` singleton and helpers for runtime
reconfiguration via the Settings panel.

Supports four providers, selected via ``NOVA_PROVIDER``:
- ``ollama``    — local models via ``langchain-ollama`` (default, no API key)
- ``openai``    — cloud models via ``langchain-openai`` (needs ``OPENAI_API_KEY``)
- ``anthropic`` — cloud models via ``langchain-anthropic`` (needs ``ANTHROPIC_API_KEY``)
- ``gemini``    — Google models via ``langchain-google-genai`` (needs ``GEMINI_API_KEY``)
"""

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)

load_dotenv()

# ── Ollama model catalogue (tier → list of known model names) ────────
#
# Names and download sizes were checked against the Ollama registry in
# December 2026. Order within a tier is by size.

OLLAMA_MODEL_TIERS: dict[str, list[str]] = {
    "basic": [
        "gemma3:1b",
        "deepseek-r1:1.5b",
        "llama3.2:1b",
        "qwen3:1.7b",
        "smollm2:1.7b",
        "llama3.2:3b",
        "phi4-mini",
        "qwen3:4b",
    ],
    "intermediate": [
        "gemma3:4b",
        "mistral",
        "llama3.1:8b",
        "deepseek-r1:8b",
        "qwen3:8b",
        "gemma4",
        "gemma4:12b",
        "gemma3:12b",
        "phi4",
        "qwen3:14b",
    ],
    "advanced": [
        "gpt-oss:20b",
        "mistral-small3.2:24b",
        "gemma3:27b",
        "qwen3.8:27b",
        "qwen3:30b",
        "command-r:35b",
        "deepseek-r1:32b",
        "qwen3:32b",
        "llama3.3:70b",
        "gpt-oss:120b",
    ],
}

# Download sizes in GB for catalogue models (shown before pulling).
OLLAMA_MODEL_SIZES_GB: dict[str, float] = {
    "gemma3:1b": 0.8, "deepseek-r1:1.5b": 1.1, "llama3.2:1b": 1.3, "qwen3:1.7b": 1.4,
    "smollm2:1.7b": 1.8, "llama3.2:3b": 2.0, "phi4-mini": 2.5, "qwen3:4b": 2.5,
    "gemma3:4b": 3.4, "mistral": 4.4, "llama3.1:8b": 4.9, "deepseek-r1:8b": 5.2,
    "qwen3:8b": 5.2, "gemma4": 6.6, "gemma4:12b": 8.0, "gemma3:12b": 8.2,
    "phi4": 9.1, "qwen3:14b": 9.3,
    "gpt-oss:20b": 13.8, "mistral-small3.2:24b": 15.2, "gemma3:27b": 17.4,
    "qwen3.8:27b": 17.7, "qwen3:30b": 18.6, "command-r:35b": 18.7,
    "deepseek-r1:32b": 19.9, "qwen3:32b": 20.2, "llama3.3:70b": 42.5,
    "gpt-oss:120b": 65.4,
}

# ── Choosing a model for this machine ────────────────────────────────
#
# NOVA needs native tool calling (about forty tool schemas) and a 16k context.
# The qwen3 family does both reliably at every size, so the default is the
# largest qwen3 that fits: gemma models tend to invent tool names. A model
# "fits" when its weights plus the context cache and the embeddings model
# leave the system room to breathe -- on Apple Silicon and on a GPU alike,
# a model that spills out of fast memory answers several times slower.
#
# Measured on a 24 GB Apple M6 with the agent evals (December 2026):
# qwen3:14b passes 11/15 at a 7 s median without reasoning and 14/15 at 48 s
# with it. Nothing larger has been measured here yet.

#: Share of total memory the GPU can use for a model: about two thirds on
#: Apple Silicon, and a fair proxy for a discrete card of similar size.
_USABLE_MEMORY_SHARE = 0.67
#: Memory beyond the weights for a 16k context cache; small models need less.
_CONTEXT_OVERHEAD_GB = 2.0

#: Preferred default per memory size, largest first: (minimum GB, model).
_DEFAULT_BY_MEMORY: list[tuple[float, str]] = [
    (48.0, "qwen3:30b"),
    (22.0, "qwen3:14b"),
    (14.0, "qwen3:8b"),
    (7.0, "qwen3:4b"),
    (0.0, "qwen3:1.7b"),
]


def total_memory_gb() -> float | None:
    """Memory of this machine in GB, or ``None`` if it cannot be read."""
    try:
        import psutil

        return psutil.virtual_memory().total / 1024**3
    except Exception:
        return None


def model_fits(name: str, memory_gb: float | None = None) -> bool | None:
    """Whether ``name`` runs comfortably here; ``None`` if that is unknown."""
    size = OLLAMA_MODEL_SIZES_GB.get(name)
    memory = total_memory_gb() if memory_gb is None else memory_gb
    if size is None or memory is None:
        return None
    overhead = min(_CONTEXT_OVERHEAD_GB, size * 0.5)
    return size + overhead <= memory * _USABLE_MEMORY_SHARE


def recommended_model(memory_gb: float | None = None) -> str:
    """The model NOVA suggests for a machine with ``memory_gb`` of memory."""
    memory = total_memory_gb() if memory_gb is None else memory_gb
    if memory is None:
        return "qwen3:8b"
    # A machine reports slightly less than its nominal size (24 GB shows as
    # 23.x on some), hence the thresholds sit a little under the round number.
    for minimum, name in _DEFAULT_BY_MEMORY:
        if memory >= minimum:
            return name
    return _DEFAULT_BY_MEMORY[-1][1]


# Flat reverse lookup: model_name → tier
_MODEL_TO_TIER: dict[str, str] = {
    m: tier for tier, models in OLLAMA_MODEL_TIERS.items() for m in models
}

# ── Configuration (env defaults, overridden by runtime settings) ─────
#
# Runtime settings changed from the UI are persisted to ``data/settings.json``
# (NOT ``.env``): writing ``.env`` would make Vite's dev server reload the whole
# page on every settings change, since its ``envDir`` is the project root.

# ``NOVA_SETTINGS_PATH`` moves the file, so a second instance keeps its own.
_SETTINGS_PATH = Path(
    os.getenv("NOVA_SETTINGS_PATH")
    or Path(__file__).resolve().parent.parent / "data" / "settings.json"
)

PROVIDER: str = os.getenv("NOVA_PROVIDER", "ollama").lower()
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Unset, the model is chosen for this machine's memory; Settings or
# ``NOVA_MODEL_NAME`` override it.
MODEL_NAME: str = os.getenv("NOVA_MODEL_NAME", "").strip() or recommended_model()
TEMPERATURE: float = float(os.getenv("NOVA_TEMPERATURE", "0.7"))
# Five idle minutes, then Ollama frees the memory; the next message loads it again.
KEEP_ALIVE: int = int(os.getenv("NOVA_KEEP_ALIVE", "300"))
# Ollama defaults to a very small context window (2048 tokens on most models),
# and NOVA's system prompt plus ~40 tool schemas exceed even 8192: Ollama then
# truncates from the top, the model loses its instructions and tool definitions,
# and starts inventing pseudo-tools ("google:calendar:create event") with
# hallucinated dates. Empirically, with every service connected the same
# request that fails at 8192 produces a perfect tool call at 16384.
_DEFAULT_NUM_CTX = 16384
NUM_CTX: int = int(os.getenv("NOVA_NUM_CTX") or _DEFAULT_NUM_CTX)
LLM_TIMEOUT: float = float(os.getenv("NOVA_LLM_TIMEOUT", "120"))
# Thinking/reasoning mode for models that support it (qwen3, deepseek-r1...).
# "true" forces it on, "false" off, unset leaves the model's own default.
# Thinking costs seconds per turn but is measurably what makes small models
# get dates and tool arguments right — disable it only for chat-heavy use.
_reasoning_env = os.getenv("NOVA_REASONING", "").strip().lower()
REASONING: bool | None = (
    True if _reasoning_env == "true" else False if _reasoning_env == "false" else None
)
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
# A key from Google AI Studio. ``GOOGLE_API_KEY`` is the name Google's own tools use.
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")

# Cloud endpoints are pinned explicitly. Left unset, the provider SDKs fall back
# to ANTHROPIC_BASE_URL / OPENAI_BASE_URL from the environment, which lets a
# local-LLM override (e.g. an Ollama URL exported for another tool) silently
# hijack the cloud path and send /v1/messages to localhost:11434.
ANTHROPIC_BASE_URL: str = os.getenv(
    "NOVA_ANTHROPIC_BASE_URL", "https://api.anthropic.com"
)
OPENAI_BASE_URL: str = os.getenv("NOVA_OPENAI_BASE_URL", "https://api.openai.com/v1")
GEMINI_BASE_URL: str = os.getenv(
    "NOVA_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"
)

# ── Automatic model routing (Ollama only; see agent/routing.py) ──────
#
# Off by default. An empty light model means "qwen3:4b if it is installed",
# an empty heavy model means "the model chosen above" (MODEL_NAME).
ROUTING_ENABLED: bool = False
LIGHT_MODEL: str = ""
HEAVY_MODEL: str = ""
#: The light model NOVA suggests when the user has not picked one.
DEFAULT_LIGHT_MODEL = "qwen3:4b"


#: Settings that are secrets: encrypted in the settings file, never returned by the API.
SECRET_SETTINGS = ("openai_api_key", "anthropic_api_key", "gemini_api_key")

#: Prefix of an encrypted value in the settings file (Fernet, key from
#: ``connections.crypto``: the OS keychain or a per-user key file).
_ENCRYPTED_PREFIX = "enc:v1:"


def _read_settings_raw() -> dict:
    """The settings file as stored (secrets still encrypted), or ``{}``."""
    try:
        data = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    except OSError as exc:
        logger.warning("Settings file unreadable: %s", type(exc).__name__)
        return {}
    return data if isinstance(data, dict) else {}


def _seal(value: str) -> str:
    """Encrypt a secret for the settings file. Raises when no key is available."""
    from connections.crypto import encrypt

    return _ENCRYPTED_PREFIX + encrypt(value)


def _unseal(name: str, value: Any) -> str | None:
    """A secret as stored -> its plain value; ``None`` when it cannot be read."""
    if not isinstance(value, str) or not value.startswith(_ENCRYPTED_PREFIX):
        return value if isinstance(value, str) else None
    from connections.crypto import decrypt

    plain = decrypt(value[len(_ENCRYPTED_PREFIX):])
    if plain is None:
        logger.warning("Stored %s could not be decrypted; enter it again in Settings", name)
    return plain


def _write_settings_raw(data: dict) -> None:
    """Replace the settings file atomically, readable by this user only (0600)."""
    _SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=f".{_SETTINGS_PATH.name}.", suffix=".tmp", dir=_SETTINGS_PATH.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:  # mkstemp creates it 0600
            json.dump(data, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, _SETTINGS_PATH)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        os.chmod(_SETTINGS_PATH, 0o600)
    except OSError:
        pass


def _migrate_plaintext_secrets(raw: dict) -> None:
    """Rewrite a settings file that still holds API keys in plain text.

    Earlier versions stored them as typed. Done in place and atomically: the
    file is replaced by its encrypted equivalent in one rename, and no
    plaintext copy is left behind. If no key is available the file is left
    as it is and the migration is tried again on the next start.
    """
    plain = [
        name for name in SECRET_SETTINGS
        if isinstance(raw.get(name), str) and raw[name] and not raw[name].startswith(_ENCRYPTED_PREFIX)
    ]
    try:
        if plain:
            sealed = dict(raw)
            for name in plain:
                sealed[name] = _seal(raw[name])
            _write_settings_raw(sealed)
            logger.info("Encrypted %d API key(s) in the settings file", len(plain))
        elif _SETTINGS_PATH.exists() and (_SETTINGS_PATH.stat().st_mode & 0o077):
            os.chmod(_SETTINGS_PATH, 0o600)
    except Exception as exc:
        logger.warning("Could not encrypt the settings file yet: %s", type(exc).__name__)


def _load_persisted_settings() -> None:
    """Override config globals from ``data/settings.json`` if present."""
    global PROVIDER, MODEL_NAME, TEMPERATURE, OLLAMA_BASE_URL
    global OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY
    global ROUTING_ENABLED, LIGHT_MODEL, HEAVY_MODEL
    data = _read_settings_raw()
    if not data:
        return
    _migrate_plaintext_secrets(data)
    PROVIDER = str(data.get("provider", PROVIDER)).lower()
    MODEL_NAME = data.get("model_name", MODEL_NAME)
    TEMPERATURE = float(data.get("temperature", TEMPERATURE))
    OLLAMA_BASE_URL = data.get("ollama_base_url", OLLAMA_BASE_URL)
    if "openai_api_key" in data:
        OPENAI_API_KEY = _unseal("openai_api_key", data["openai_api_key"]) or OPENAI_API_KEY
    if "anthropic_api_key" in data:
        ANTHROPIC_API_KEY = _unseal("anthropic_api_key", data["anthropic_api_key"]) or ANTHROPIC_API_KEY
    if "gemini_api_key" in data:
        GEMINI_API_KEY = _unseal("gemini_api_key", data["gemini_api_key"]) or GEMINI_API_KEY
    ROUTING_ENABLED = bool(data.get("routing_enabled", ROUTING_ENABLED))
    LIGHT_MODEL = str(data.get("light_model", LIGHT_MODEL) or "")
    HEAVY_MODEL = str(data.get("heavy_model", HEAVY_MODEL) or "")


def _persist_settings(updates: dict) -> None:
    """Merge ``updates`` into ``data/settings.json``, encrypting secrets.

    A secret that cannot be encrypted (no key reachable) is kept in memory
    for this run and not written, rather than written in plain text.
    """
    try:
        current = _read_settings_raw()
        for name, value in updates.items():
            if name in SECRET_SETTINGS and value:
                try:
                    current[name] = _seal(str(value))
                except Exception as exc:
                    logger.warning("Not saving %s: it could not be encrypted (%s)", name, type(exc).__name__)
            else:
                current[name] = value
        _write_settings_raw(current)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to persist settings: %s", type(exc).__name__)


_load_persisted_settings()

llm: Any | None = None

#: Ollama clients for the models a routed turn asked for (or the main model,
#: once its traits call for another ``think``), by name. Building one contacts
#: nothing; Ollama loads the model on the first request.
_routed_llms: dict[str, Any] = {}


def _build_ollama_kwargs(name: str | None = None) -> dict:
    """Build kwargs dict for ChatOllama, including optional parameters."""
    name = name or MODEL_NAME
    kwargs: dict = {
        "model": name,
        "temperature": TEMPERATURE,
        "base_url": OLLAMA_BASE_URL,
        "keep_alive": KEEP_ALIVE,
        "client_kwargs": {"timeout": httpx.Timeout(LLM_TIMEOUT)},
        "async_client_kwargs": {"timeout": httpx.Timeout(LLM_TIMEOUT)},
        "num_ctx": NUM_CTX,
    }
    reasoning = reasoning_for(name)
    if reasoning is not None:
        kwargs["reasoning"] = reasoning
    return kwargs


# ── What a local model can do (thinking), from Ollama's /api/show ────
#
# ``/api/show`` reads the model's manifest; it never loads the model.


@dataclass(frozen=True)
class ModelTraits:
    """What NOVA needs to know about a local model to read its replies."""

    #: Ollama lists ``thinking`` among the model's capabilities.
    thinking: bool = False
    #: Its chat template opens ``<think>`` for the model, unconditionally: it
    #: reasons whatever ``think`` says, and with ``think: false`` the reasoning
    #: lands in the reply text closed by a lone ``</think>`` (qwen3:4b).
    forces_thinking: bool = False


_model_traits: dict[str, ModelTraits] = {}

# The generation prompt ends with an open <think>, possibly followed by the
# closing of template blocks ({{ end }}, {%- endif %}) and whitespace.
_FORCED_THINK = re.compile(r"<think>\s*(?:(?:\{\{-?\s*end\s*-?\}\}|\{%-?\s*end\w*\s*-?%\})\s*)*$")


def _traits_from_show(data: dict) -> ModelTraits:
    capabilities = data.get("capabilities") or []
    thinking = "thinking" in capabilities
    template = str(data.get("template") or "")
    return ModelTraits(thinking=thinking, forces_thinking=thinking and bool(_FORCED_THINK.search(template)))


async def _fetch_model_traits(name: str) -> ModelTraits | None:
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/show", json={"model": name}, timeout=3)
            resp.raise_for_status()
            return _traits_from_show(resp.json())
    except Exception as exc:
        logger.warning("Cannot read the capabilities of %s: %s", name, exc)
        return None


def model_traits(name: str) -> ModelTraits | None:
    """What is known about ``name``; ``None`` until :func:`learn_model_traits` ran."""
    return _model_traits.get(name)


async def learn_model_traits(*names: str) -> None:
    """Ask Ollama once per model name what it can do; cached for the process.

    Cheap (no model is loaded) and silent on failure: a model whose traits are
    unknown keeps the configured reasoning setting, and its replies are still
    split as text.
    """
    if PROVIDER != "ollama":
        return
    for name in dict.fromkeys(n for n in names if n):
        if name in _model_traits:
            continue
        traits = await _fetch_model_traits(name)
        if traits is not None:
            _model_traits[name] = traits


def reasoning_for(name: str) -> bool | None:
    """The ``reasoning`` (Ollama ``think``) to send with a request to ``name``.

    - traits unknown: the configured :data:`REASONING`, as before;
    - no thinking capability: never set -- Ollama rejects ``think: true``
      for such a model, and ``false`` changes nothing;
    - a template that forces thinking: ``True`` -- the model reasons whatever
      it is told, and only ``think: true`` makes Ollama hand the reasoning over
      separately instead of inside the reply;
    - otherwise :data:`REASONING`, with "unset" meaning ``True``: Ollama's
      default for a thinking model is to think, and asking for it explicitly
      is what keeps the reasoning out of the reply text.
    """
    traits = _model_traits.get(name)
    if traits is None:
        return REASONING
    if not traits.thinking:
        return None
    if traits.forces_thinking or REASONING is None:
        return True
    return REASONING


# Cloud models answer in one piece unless asked to stream, even though the chat
# listens for tokens: the reply then appears all at once after a long silence.
# (ChatOllama streams by itself.)
_STREAM_CLOUD = True


def _build_llm() -> Any | None:
    """Construct the LLM client for the active provider (or ``None`` on failure)."""
    try:
        if PROVIDER == "openai":
            if not OPENAI_API_KEY:
                logger.warning("OpenAI selected but OPENAI_API_KEY is not set")
                return None
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=MODEL_NAME,
                temperature=TEMPERATURE,
                api_key=OPENAI_API_KEY,
                base_url=OPENAI_BASE_URL,
                timeout=LLM_TIMEOUT,
                streaming=_STREAM_CLOUD,
            )

        if PROVIDER == "anthropic":
            if not ANTHROPIC_API_KEY:
                logger.warning("Anthropic selected but ANTHROPIC_API_KEY is not set")
                return None
            from langchain_anthropic import ChatAnthropic

            # NOTE: the newest Claude models (Opus 4.x, Sonnet 5, Fable 5) reject
            # ``temperature`` with a 400, so we omit it for the Anthropic path.
            return ChatAnthropic(
                model=MODEL_NAME,
                api_key=ANTHROPIC_API_KEY,
                base_url=ANTHROPIC_BASE_URL,
                timeout=LLM_TIMEOUT,
                streaming=_STREAM_CLOUD,
                max_tokens=4096,
            )

        if PROVIDER == "gemini":
            if not GEMINI_API_KEY:
                logger.warning("Gemini selected but GEMINI_API_KEY is not set")
                return None
            from langchain_google_genai import ChatGoogleGenerativeAI

            # Gemini models think before they write, which is most of the wait
            # on a short question. ``NOVA_REASONING=false`` asks for none; left
            # unset, the model decides. (Some models refuse to think less.)
            thinking = {"thinking_budget": 0} if REASONING is False else {}
            return ChatGoogleGenerativeAI(
                **thinking,
                model=MODEL_NAME,
                temperature=TEMPERATURE,
                google_api_key=GEMINI_API_KEY,
                base_url=GEMINI_BASE_URL,
                timeout=LLM_TIMEOUT,
                streaming=_STREAM_CLOUD,
            )

        # Default: Ollama (local)
        return ChatOllama(**_build_ollama_kwargs())
    except Exception as e:
        logger.error("Failed to initialise LLM for provider '%s': %s", PROVIDER, e)
        return None


llm = _build_llm()
if llm is not None:
    logger.info("LLM initialised – provider=%s model=%s", PROVIDER, MODEL_NAME)




def _build_ollama_model(name: str) -> Any:
    """A client for ``name`` with the same options as the main one."""
    return ChatOllama(**_build_ollama_kwargs(name))


def _client_reasoning(client: Any) -> bool | None:
    return getattr(client, "reasoning", REASONING)


def routing_active() -> bool:
    """Whether turns are routed between a light and a heavy model."""
    return ROUTING_ENABLED and PROVIDER == "ollama"


def heavy_model_name() -> str:
    """The model for heavy turns, routines and A2A (the main model by default)."""
    return HEAVY_MODEL or MODEL_NAME


def active_model_name() -> str:
    """The model that answers in the current context.

    A routed chat turn sets :data:`agent.routing.current_route`; anything else
    (routines, A2A, the review panel) gets the heavy model while routing is
    on, and the one main model when it is off or the provider is a cloud one.
    """
    if not routing_active():
        return MODEL_NAME
    from agent.routing import current_route

    route = current_route.get()
    return route.model if route is not None and route.model else heavy_model_name()


def get_llm() -> Any | None:
    """Return the LLM for the current context (may be ``None``).

    The main client unless routing picked another model for this turn; never
    a global change, so two chats running at once each keep their own model.
    """
    name = active_model_name()
    if llm is None:
        return llm
    # Once Ollama has said what the model can do, its client must ask for the
    # matching ``think`` (see ``reasoning_for``); until then the main client is
    # used as it was built.
    known = PROVIDER == "ollama" and name in _model_traits
    if name == MODEL_NAME and (not known or _client_reasoning(llm) == reasoning_for(name)):
        return llm
    cached = _routed_llms.get(name)
    if cached is not None and known and _client_reasoning(cached) != reasoning_for(name):
        _routed_llms.pop(name)
    if name not in _routed_llms:
        try:
            _routed_llms[name] = _build_ollama_model(name)
        except Exception as exc:
            logger.error("Failed to build a client for %s: %s", name, exc)
            return llm
    return _routed_llms[name]


async def resolved_light_model() -> str:
    """The light model to use: the chosen one, else qwen3:4b if installed, else ''."""
    if LIGHT_MODEL:
        return LIGHT_MODEL
    installed = {m["name"] for m in await list_ollama_models()}
    return DEFAULT_LIGHT_MODEL if DEFAULT_LIGHT_MODEL in installed else ""


async def list_ollama_models() -> list[dict[str, Any]]:
    """Query the local Ollama instance for downloaded models.

    Returns a list of dicts with ``name``, ``size``, ``modified_at``,
    and ``tier`` (basic / intermediate / advanced / unknown).
    """
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        logger.warning("Cannot reach Ollama at %s: %s", OLLAMA_BASE_URL, exc)
        return []

    models: list[dict[str, Any]] = []
    for m in data.get("models", []):
        name: str = m.get("name", "")
        tier = _MODEL_TO_TIER.get(name, _MODEL_TO_TIER.get(name.split(":")[0], "unknown"))
        models.append({
            "name": name,
            "size": m.get("size", 0),
            "modified_at": m.get("modified_at", ""),
            "tier": tier,
        })
    return sorted(models, key=lambda x: x["name"])


def _mask(key: str) -> str:
    """Mask an API key for display (keeps a short prefix/suffix)."""
    if not key:
        return ""
    if len(key) <= 12:
        return "****"
    return f"{key[:6]}...{key[-4:]}"


def get_ollama_base_url() -> str:
    """Where Ollama is *now*, after any change made in Settings.

    Read through this, never ``from agent.llm import OLLAMA_BASE_URL``: an
    imported name keeps the value it had at import time, which is how the
    status, pull, health check and embeddings kept talking to the old URL
    after the user changed it.
    """
    return OLLAMA_BASE_URL


def get_settings() -> dict:
    """Return current LLM / provider settings."""
    return {
        "provider": PROVIDER,
        "model_name": MODEL_NAME,
        "temperature": TEMPERATURE,
        "ollama_base_url": OLLAMA_BASE_URL,
        "model_tiers": OLLAMA_MODEL_TIERS,
        "openai_key_set": bool(OPENAI_API_KEY),
        "anthropic_key_set": bool(ANTHROPIC_API_KEY),
        "openai_key_masked": _mask(OPENAI_API_KEY),
        "anthropic_key_masked": _mask(ANTHROPIC_API_KEY),
        "gemini_key_set": bool(GEMINI_API_KEY),
        "gemini_key_masked": _mask(GEMINI_API_KEY),
        "routing_enabled": ROUTING_ENABLED,
        "light_model": LIGHT_MODEL,
        "heavy_model": heavy_model_name(),
    }


def reinitialize_llm(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    ollama_base_url: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    anthropic_api_key: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    routing_enabled: Optional[bool] = None,
    light_model: Optional[str] = None,
    heavy_model: Optional[str] = None,
) -> bool:
    """Reinitialize the LLM with new parameters and persist to ``.env``.

    Transactional: the candidate values are applied and the LLM is built
    first; globals and the ``.env`` file are only persisted when the build
    succeeds. On failure the previous configuration is restored untouched.
    """
    global llm, PROVIDER, MODEL_NAME, TEMPERATURE, OLLAMA_BASE_URL
    global OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY
    global ROUTING_ENABLED, LIGHT_MODEL, HEAVY_MODEL

    snapshot = (PROVIDER, MODEL_NAME, TEMPERATURE, OLLAMA_BASE_URL,
                OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY)

    # Apply candidates to the module globals so ``_build_llm`` sees them.
    if provider is not None:
        PROVIDER = provider.lower()
    if model_name is not None:
        MODEL_NAME = model_name
    if temperature is not None:
        TEMPERATURE = temperature
    if ollama_base_url is not None:
        OLLAMA_BASE_URL = ollama_base_url
    if openai_api_key is not None:
        OPENAI_API_KEY = openai_api_key
    if anthropic_api_key is not None:
        ANTHROPIC_API_KEY = anthropic_api_key
    if gemini_api_key is not None:
        GEMINI_API_KEY = gemini_api_key

    candidate = _build_llm()
    if candidate is None:
        # Roll back — nothing is persisted.
        (PROVIDER, MODEL_NAME, TEMPERATURE, OLLAMA_BASE_URL,
         OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY) = snapshot
        logger.error("LLM reinitialisation failed; configuration unchanged")
        return False

    # Commit: build succeeded — persist changed keys to data/settings.json.
    llm = candidate
    _routed_llms.clear()  # their options (URL, temperature) may have changed
    if ollama_base_url is not None:
        _model_traits.clear()  # another Ollama may hold other models under the same names
    updates: dict = {}
    if routing_enabled is not None:
        ROUTING_ENABLED = updates["routing_enabled"] = bool(routing_enabled)
    if light_model is not None:
        LIGHT_MODEL = updates["light_model"] = light_model.strip()
    if heavy_model is not None:
        HEAVY_MODEL = updates["heavy_model"] = heavy_model.strip()
    if provider is not None:
        updates["provider"] = PROVIDER
    if model_name is not None:
        updates["model_name"] = MODEL_NAME
    if temperature is not None:
        updates["temperature"] = TEMPERATURE
    if ollama_base_url is not None:
        updates["ollama_base_url"] = OLLAMA_BASE_URL
    if openai_api_key is not None:
        updates["openai_api_key"] = OPENAI_API_KEY
    if anthropic_api_key is not None:
        updates["anthropic_api_key"] = ANTHROPIC_API_KEY
    if gemini_api_key is not None:
        updates["gemini_api_key"] = GEMINI_API_KEY
    if updates:
        _persist_settings(updates)

    logger.info(
        "LLM reinitialised – provider=%s model=%s temp=%.2f",
        PROVIDER, MODEL_NAME, TEMPERATURE,
    )
    return True
