"""Project-wide test fixtures.

The API modules default their storage paths to the real ``data/`` directory.
Tests must never touch it — a test run once wiped real chat sessions — so
every path is redirected to a per-test temporary directory before anything
else runs.
"""

from __future__ import annotations

import os
import tempfile

import pytest

# Set before any test module imports the app: ``agent.llm`` reads (and
# migrates) the settings file at import time, and ``connections.crypto`` would
# otherwise look for the encryption key in the owner's keychain, the per-user
# key folder and ``data/.connection_key``. None of them may be touched.
_IMPORT_DIR = tempfile.mkdtemp(prefix="nova-tests-")
os.environ["NOVA_SETTINGS_PATH"] = os.path.join(_IMPORT_DIR, "settings.json")
os.environ["NOVA_KEYCHAIN"] = "off"
os.environ["NOVA_KEY_DIR"] = os.path.join(_IMPORT_DIR, "keys")
os.environ["NOVA_LEGACY_KEY_FILE"] = os.path.join(_IMPORT_DIR, "legacy.key")
os.environ["CONNECTIONS_DB_PATH"] = os.path.join(_IMPORT_DIR, "connections.db")


@pytest.fixture(autouse=True)
def isolate_data_dir(tmp_path, monkeypatch):
    """Keep every test away from the developer's real ``data/`` directory."""
    # Chat session JSON files (api.routes writes them on every turn).
    # No try/except: if this attribute ever moves, the suite must fail loudly
    # rather than quietly write to the real data/sessions again.
    from api import routes

    monkeypatch.setattr(routes, "_SESSIONS_DIR", tmp_path / "sessions")

    # Databases resolved through environment variables at call time.
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("SCHEDULER_DB_PATH", str(tmp_path / "scheduler.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    # Connections default is handled per-suite (they also need a fresh
    # encryption key); this is the safety net for everything else.
    monkeypatch.setenv("CONNECTIONS_DB_PATH", str(tmp_path / "connections.db"))
    monkeypatch.setenv("ACTIONS_PATH", str(tmp_path / "pending_actions.json"))
    # File tools read only from the workspace; never the developer's ~/NOVA.
    monkeypatch.setenv("NOVA_WORKSPACE_DIR", str(tmp_path / "workspace"))
    # The brain is the user's memory; never the real nova-sys folder.
    monkeypatch.setenv("NOVA_SYS_DIR", str(tmp_path / "nova-sys"))

    # The encryption key: never the real keychain, key folder or data/ file,
    # and a fresh one per test unless the test sets NOVA_ENCRYPTION_KEY.
    from connections import crypto

    monkeypatch.setenv("NOVA_KEYCHAIN", "off")
    monkeypatch.setenv("NOVA_KEY_DIR", str(tmp_path / "keys"))
    monkeypatch.setenv("NOVA_LEGACY_KEY_FILE", str(tmp_path / "legacy-data" / ".connection_key"))
    monkeypatch.setattr(crypto, "_fernet", None)

    # Settings changed through reinitialize_llm are persisted; never into the
    # owner's real data/settings.json. Routing starts off whatever that file
    # says, so a test only sees it when it turns it on.
    from agent import llm

    monkeypatch.setattr(llm, "_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(llm, "ROUTING_ENABLED", False)
    monkeypatch.setattr(llm, "LIGHT_MODEL", "")
    monkeypatch.setattr(llm, "HEAVY_MODEL", "")


@pytest.fixture(autouse=True)
def no_ollama_show(monkeypatch):
    """No test asks the real Ollama what a model can do; a test that cares sets traits."""
    from agent import llm

    async def unknown(name):
        return None

    monkeypatch.setattr(llm, "_fetch_model_traits", unknown)
    monkeypatch.setattr(llm, "_model_traits", {})
