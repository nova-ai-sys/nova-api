"""Secrets at rest: where the encryption key lives, its migration out of
``data/``, and API keys encrypted in the settings file.

Every path is a temporary one and the keychain is a fake: no test reads or
writes the owner's real keychain, key folder, settings or data folder.
"""

from __future__ import annotations

import json
import sqlite3
import stat

import pytest
from cryptography.fernet import Fernet

from agent import llm
from connections import crypto


class FakeKeychain:
    priority = 5

    def __init__(self, fail_reads: bool = False):
        self.items: dict[tuple[str, str], str] = {}
        self.fail_reads = fail_reads

    def get_password(self, service, account):
        if self.fail_reads:
            raise RuntimeError("keychain locked")
        return self.items.get((service, account))

    def set_password(self, service, account, value):
        self.items[(service, account)] = value


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.delenv("NOVA_ENCRYPTION_KEY", raising=False)
    legacy = tmp_path / "data" / ".connection_key"
    db = tmp_path / "data" / "nova_connections.db"
    legacy.parent.mkdir()
    monkeypatch.setenv("NOVA_LEGACY_KEY_FILE", str(legacy))
    monkeypatch.setenv("CONNECTIONS_DB_PATH", str(db))
    monkeypatch.setenv("NOVA_KEY_DIR", str(tmp_path / "keys"))
    monkeypatch.setattr(crypto, "_fernet", None)
    return {"legacy": legacy, "db": db, "keyfile": tmp_path / "keys" / crypto.KEY_FILE_NAME}


def use_keychain(monkeypatch, keychain):
    monkeypatch.setattr(crypto, "_keyring", lambda: keychain)


def no_keychain(monkeypatch):
    monkeypatch.setattr(crypto, "_keyring", lambda: None)


def store_token(db, key: bytes, token: str) -> str:
    ciphertext = Fernet(key).encrypt(token.encode()).decode()
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS service_connections (access_token TEXT, refresh_token TEXT)")
    con.execute("INSERT INTO service_connections VALUES (?, NULL)", (ciphertext,))
    con.commit()
    con.close()
    return ciphertext


def fresh_process():
    """What a restart does: forget the loaded key."""
    crypto._fernet = None


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# ── Where the key lives ──────────────────────────────────────────────


def test_a_new_key_goes_to_the_keychain_when_there_is_one(paths, monkeypatch):
    keychain = FakeKeychain()
    use_keychain(monkeypatch, keychain)
    secret = crypto.encrypt("token")
    assert keychain.items[(crypto.KEYCHAIN_SERVICE, crypto.KEYCHAIN_ACCOUNT)]
    assert not paths["keyfile"].exists() and not paths["legacy"].exists()
    fresh_process()
    assert crypto.decrypt(secret) == "token"


def test_without_a_keychain_the_key_file_is_private_and_outside_data(paths, monkeypatch):
    no_keychain(monkeypatch)
    secret = crypto.encrypt("token")
    assert paths["keyfile"].exists() and not paths["legacy"].exists()
    assert mode(paths["keyfile"]) == 0o600
    assert mode(paths["keyfile"].parent) == 0o700
    fresh_process()
    assert crypto.decrypt(secret) == "token"


def test_the_environment_key_always_wins(paths, monkeypatch):
    keychain = FakeKeychain()
    use_keychain(monkeypatch, keychain)
    key = Fernet.generate_key()
    monkeypatch.setenv("NOVA_ENCRYPTION_KEY", key.decode())
    assert Fernet(key).decrypt(crypto.encrypt("x").encode()) == b"x"
    assert not keychain.items and not paths["keyfile"].exists()


def test_the_default_key_folder_is_per_user_and_not_the_data_folder(monkeypatch):
    monkeypatch.delenv("NOVA_KEY_DIR", raising=False)
    folder = crypto.key_dir()
    assert "data" not in folder.parts
    assert str(folder).startswith(str(crypto.Path.home()))


# ── Migration of data/.connection_key ───────────────────────────────


def test_the_old_key_moves_to_the_keychain_and_tokens_still_open(paths, monkeypatch):
    key = Fernet.generate_key()
    paths["legacy"].write_bytes(key)
    ciphertext = store_token(paths["db"], key, "live-token")
    keychain = FakeKeychain()
    use_keychain(monkeypatch, keychain)

    assert crypto.decrypt(ciphertext) == "live-token"
    assert not paths["legacy"].exists()
    assert keychain.items[(crypto.KEYCHAIN_SERVICE, crypto.KEYCHAIN_ACCOUNT)] == key.decode()

    # Idempotent: the next start finds it in the keychain.
    fresh_process()
    assert crypto.decrypt(ciphertext) == "live-token"


def test_the_old_key_moves_to_the_key_file_without_a_keychain(paths, monkeypatch):
    key = Fernet.generate_key()
    paths["legacy"].write_bytes(key + b"\n")
    ciphertext = store_token(paths["db"], key, "live-token")
    no_keychain(monkeypatch)

    assert crypto.decrypt(ciphertext) == "live-token"
    assert not paths["legacy"].exists()
    assert paths["keyfile"].read_bytes().strip() == key
    assert mode(paths["keyfile"]) == 0o600
    fresh_process()
    assert crypto.decrypt(ciphertext) == "live-token"


def test_an_old_key_that_does_not_open_the_tokens_is_left_alone(paths, monkeypatch):
    real = Fernet.generate_key()
    ciphertext = store_token(paths["db"], real, "live-token")
    paths["legacy"].write_bytes(Fernet.generate_key())
    keychain = FakeKeychain()
    use_keychain(monkeypatch, keychain)

    assert crypto.decrypt(ciphertext) is None
    assert paths["legacy"].exists()
    assert not keychain.items and not paths["keyfile"].exists()


def test_the_old_file_stays_when_the_key_cannot_be_saved_elsewhere(paths, monkeypatch):
    key = Fernet.generate_key()
    paths["legacy"].write_bytes(key)
    ciphertext = store_token(paths["db"], key, "live-token")
    no_keychain(monkeypatch)
    monkeypatch.setattr(crypto, "_write_key_file", lambda key: False)

    assert crypto.decrypt(ciphertext) == "live-token"
    assert paths["legacy"].read_bytes() == key


def test_a_keychain_that_cannot_be_read_never_gets_a_new_key(paths, monkeypatch):
    use_keychain(monkeypatch, FakeKeychain(fail_reads=True))
    with pytest.raises(crypto.KeyUnavailableError):
        crypto.encrypt("x")
    assert crypto.decrypt("gAAAAA-anything") is None
    assert not paths["keyfile"].exists()


def test_a_locked_keychain_still_lets_the_old_key_move_to_a_file(paths, monkeypatch):
    key = Fernet.generate_key()
    paths["legacy"].write_bytes(key)
    ciphertext = store_token(paths["db"], key, "live-token")
    use_keychain(monkeypatch, FakeKeychain(fail_reads=True))

    assert crypto.decrypt(ciphertext) == "live-token"
    assert not paths["legacy"].exists() and paths["keyfile"].exists()


# ── API keys in the settings file ───────────────────────────────────


@pytest.fixture
def settings_file(tmp_path, monkeypatch, paths):
    no_keychain(monkeypatch)
    path = tmp_path / "settings.json"
    monkeypatch.setattr(llm, "_SETTINGS_PATH", path)
    for name in ("PROVIDER", "MODEL_NAME", "TEMPERATURE", "OLLAMA_BASE_URL",
                 "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
                 "ROUTING_ENABLED", "LIGHT_MODEL", "HEAVY_MODEL", "llm"):
        monkeypatch.setattr(llm, name, getattr(llm, name))
    return path


def test_a_plaintext_settings_file_is_encrypted_in_place_without_losing_values(settings_file):
    original = {
        "provider": "anthropic",
        "model_name": "claude-x",
        "temperature": 0.3,
        "openai_api_key": "sk-openai-plain-1234567890",
        "anthropic_api_key": "sk-ant-plain-1234567890",
        "gemini_api_key": "",
        "routing_enabled": True,
    }
    settings_file.write_text(json.dumps(original))
    settings_file.chmod(0o644)

    llm._load_persisted_settings()

    assert llm.OPENAI_API_KEY == "sk-openai-plain-1234567890"
    assert llm.ANTHROPIC_API_KEY == "sk-ant-plain-1234567890"
    assert (llm.PROVIDER, llm.MODEL_NAME, llm.TEMPERATURE) == ("anthropic", "claude-x", 0.3)
    text = settings_file.read_text()
    assert "plain-1234567890" not in text
    stored = json.loads(text)
    assert stored["openai_api_key"].startswith("enc:v1:")
    assert stored["anthropic_api_key"].startswith("enc:v1:")
    assert stored["gemini_api_key"] == "" and stored["routing_enabled"] is True
    assert mode(settings_file) == 0o600
    # No plaintext copy or temp file left next to it.
    assert [p.name for p in settings_file.parent.glob("*settings*")] == ["settings.json"]

    # Idempotent: a second start (the --reload case) reads the same values.
    before = settings_file.read_text()
    fresh_process()
    llm.OPENAI_API_KEY = ""
    llm._load_persisted_settings()
    assert llm.OPENAI_API_KEY == "sk-openai-plain-1234567890"
    assert settings_file.read_text() == before


def test_saving_a_key_writes_it_encrypted_and_private(settings_file):
    llm._persist_settings({"openai_api_key": "sk-new-secret-abcdef", "model_name": "gpt"})
    text = settings_file.read_text()
    assert "sk-new-secret-abcdef" not in text and '"model_name": "gpt"' in text
    assert mode(settings_file) == 0o600
    llm.OPENAI_API_KEY = ""
    llm._load_persisted_settings()
    assert llm.OPENAI_API_KEY == "sk-new-secret-abcdef"


def test_a_key_that_cannot_be_encrypted_is_not_written_in_plain_text(settings_file, monkeypatch):
    def no_key(value):
        raise crypto.KeyUnavailableError("locked")

    monkeypatch.setattr(llm, "_seal", no_key)
    llm._persist_settings({"openai_api_key": "sk-would-leak", "model_name": "gpt"})
    text = settings_file.read_text()
    assert "sk-would-leak" not in text and '"model_name": "gpt"' in text


def test_a_plaintext_file_stays_readable_when_no_key_is_available(settings_file, monkeypatch):
    settings_file.write_text(json.dumps({"openai_api_key": "sk-plain-kept"}))

    def no_key(value):
        raise crypto.KeyUnavailableError("locked")

    monkeypatch.setattr(llm, "_seal", no_key)
    llm._load_persisted_settings()
    assert llm.OPENAI_API_KEY == "sk-plain-kept"
    assert json.loads(settings_file.read_text()) == {"openai_api_key": "sk-plain-kept"}


def test_the_settings_api_never_returns_a_key(settings_file, monkeypatch):
    monkeypatch.setattr(llm, "OPENAI_API_KEY", "sk-very-secret-value-0000")
    monkeypatch.setattr(llm, "ANTHROPIC_API_KEY", "sk-ant-very-secret-value-1111")
    from fastapi.testclient import TestClient

    from api.main import create_app

    client = TestClient(create_app())
    body = client.get("/api/v1/settings").text
    assert "very-secret" not in body
    data = json.loads(body)
    assert data["openai_key_set"] is True and data["anthropic_key_set"] is True
