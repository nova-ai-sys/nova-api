"""Symmetric encryption for secrets at rest (OAuth tokens, API keys).

Secrets are encrypted with Fernet (AES-128-CBC + HMAC) before they are written
to disk, so a copied database or settings file does not expose live
credentials.

Where the key lives, in order of precedence:

1. ``NOVA_ENCRYPTION_KEY`` -- always wins when set.
2. The operating system's keychain (macOS Keychain, Windows Credential
   Manager, Secret Service on Linux), through the ``keyring`` library that
   NOVA's MCP stack already installs. ``NOVA_KEYCHAIN=off`` skips it.
3. A key file in a per-user folder *outside* NOVA's data folder:
   ``~/Library/Application Support/NOVA`` on macOS, ``%APPDATA%\\NOVA`` on
   Windows, ``$XDG_CONFIG_HOME/nova`` (``~/.config/nova``) elsewhere, or
   ``NOVA_KEY_DIR``. The folder is 0700 and the file 0600.

The key used to sit next to the tokens in ``data/.connection_key``, so a
copy of ``data/`` carried both lock and key. That file is migrated once: the
key is checked against the stored tokens, saved in the keychain (or the key
file), read back, and only then is the old file deleted. A key that does not
open the stored tokens is left exactly where it is and still used.

A key is only ever generated when none exists anywhere. If the keychain
exists but cannot be read (locked, access denied), no new key is made: that
would orphan every secret encrypted with the one in the keychain. Reading a
secret then fails softly (``decrypt`` returns ``None``) until it can be read.
"""

from __future__ import annotations

import os
import sqlite3
import stat
import sys
import tempfile
from pathlib import Path
from typing import Iterable

import structlog
from cryptography.fernet import Fernet, InvalidToken

logger = structlog.stdlib.get_logger(__name__)

#: Name of the keychain entry: service and account.
KEYCHAIN_SERVICE = "NOVA"
KEYCHAIN_ACCOUNT = "connection-encryption-key"

#: Name of the key file inside the per-user key folder.
KEY_FILE_NAME = "connection.key"

#: Where earlier versions kept the key, relative to the working directory.
_LEGACY_KEY_FILE = Path("data") / ".connection_key"

_fernet: Fernet | None = None


class KeyUnavailableError(RuntimeError):
    """The encryption key exists somewhere but cannot be read right now."""


# ── Locations ────────────────────────────────────────────────────────


def key_dir() -> Path:
    """The per-user folder that holds the key file when there is no keychain."""
    override = os.getenv("NOVA_KEY_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "NOVA"
    if os.name == "nt":
        return Path(os.getenv("APPDATA") or home / "AppData" / "Roaming") / "NOVA"
    return Path(os.getenv("XDG_CONFIG_HOME") or home / ".config") / "nova"


def key_file() -> Path:
    return key_dir() / KEY_FILE_NAME


def legacy_key_file() -> Path:
    """The old key location (``data/.connection_key``), overridable for tests."""
    override = os.getenv("NOVA_LEGACY_KEY_FILE", "").strip()
    return Path(override) if override else _LEGACY_KEY_FILE


# ── Keychain ─────────────────────────────────────────────────────────


def _keychain_enabled() -> bool:
    return os.getenv("NOVA_KEYCHAIN", "on").strip().lower() not in {"off", "0", "false", "no"}


def _keyring():
    """The keyring backend, or ``None`` when there is no usable one."""
    if not _keychain_enabled():
        return None
    try:
        import keyring
    except Exception:  # not installed: a dependency of a dependency only
        return None
    try:
        backend = keyring.get_keyring()
        # The "fail" (0) and "null" (-1) backends mean no keychain exists.
        if float(getattr(backend, "priority", 0)) <= 0:
            return None
    except Exception:
        return None
    return backend


# ── Key file ─────────────────────────────────────────────────────────


def _tighten(path: Path, mode: int) -> None:
    """Best effort chmod (a no-op on most Windows setups)."""
    try:
        if stat.S_IMODE(path.stat().st_mode) != mode:
            path.chmod(mode)
    except OSError:
        pass


def _write_key_file(key: bytes) -> bool:
    """Create the key file (0600, folder 0700). Never overwrites an existing one."""
    folder = key_dir()
    path = folder / KEY_FILE_NAME
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        _tighten(folder, 0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another NOVA process got there first; the caller reads it back.
        return path.read_bytes().strip() == key
    except OSError as exc:
        logger.warning("could not write the key file", path=str(path), error=str(exc))
        return False
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(key)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError as exc:
        logger.warning("could not write the key file", path=str(path), error=str(exc))
        try:
            path.unlink()
        except OSError:
            pass
        return False
    _tighten(path, 0o600)
    return path.read_bytes().strip() == key


# ── Legacy migration ─────────────────────────────────────────────────


def _stored_ciphertexts(limit: int = 50) -> list[str]:
    """Some encrypted values from the connections database, to test a key on."""
    db_path = os.getenv("CONNECTIONS_DB_PATH", os.path.join("data", "nova_connections.db"))
    if not os.path.exists(db_path):
        return []
    values: list[str] = []
    try:
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return []
    try:
        for query in (
            "SELECT access_token FROM service_connections",
            "SELECT refresh_token FROM service_connections",
            "SELECT client_secret FROM provider_credentials",
        ):
            try:
                values += [row[0] for row in db.execute(query).fetchall() if row[0]]
            except sqlite3.Error:
                continue
    finally:
        db.close()
    return values[:limit]


def _opens_any(key: bytes, ciphertexts: Iterable[str]) -> bool:
    fernet = Fernet(key)
    for value in ciphertexts:
        try:
            fernet.decrypt(value.encode())
            return True
        except (InvalidToken, ValueError):
            continue
    return False


def _valid_key(key: bytes) -> bool:
    try:
        Fernet(key)
        return True
    except (ValueError, TypeError):
        return False


def _save_key(key: bytes, keychain_state: str) -> str | None:
    """Store ``key`` in the keychain if it is usable, else the key file.

    Returns where it went ("keychain" or "file"), only after reading it back.
    """
    backend = _keyring() if keychain_state == "empty" else None
    if backend is not None:
        try:
            backend.set_password(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, key.decode())
            if (backend.get_password(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT) or "").encode() == key:
                return "keychain"
            logger.warning("the keychain did not return the key it was given; using a key file")
        except Exception as exc:
            logger.warning("could not save the key in the keychain; using a key file", error=str(exc))
    if _write_key_file(key):
        return "file"
    return None


def _migrate_legacy(legacy: Path, keychain_state: str) -> bytes:
    """Move the key out of ``data/``; keep the old file unless that fully worked."""
    key = legacy.read_bytes().strip()
    if not _valid_key(key):
        raise KeyUnavailableError(f"{legacy} does not hold a valid encryption key")

    samples = _stored_ciphertexts()
    if samples and not _opens_any(key, samples):
        logger.warning(
            "the old key file does not open the stored tokens; leaving it in place",
            path=str(legacy),
        )
        return key

    location = _save_key(key, keychain_state)
    if location is None:
        logger.warning("could not move the encryption key; still using the old file", path=str(legacy))
        return key
    try:
        legacy.unlink()
    except FileNotFoundError:
        pass  # another NOVA process migrated it at the same moment
    except OSError as exc:
        logger.warning("could not delete the old key file", path=str(legacy), error=str(exc))
    logger.info(
        "moved the encryption key out of the data folder",
        to=location if location == "keychain" else str(key_file()),
    )
    return key


# ── Loading ──────────────────────────────────────────────────────────


def _load_or_create_key() -> bytes:
    """Return the Fernet key from wherever it lives, creating one only if none exists."""
    env_key = os.getenv("NOVA_ENCRYPTION_KEY", "").strip()
    if env_key:
        return env_key.encode()

    keychain_state = "unavailable"
    backend = _keyring()
    if backend is not None:
        try:
            stored = backend.get_password(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
        except Exception as exc:
            keychain_state = "error"
            logger.warning("the keychain could not be read", error=str(exc))
        else:
            if stored:
                return stored.strip().encode()
            keychain_state = "empty"

    path = key_file()
    if path.exists():
        _tighten(path, 0o600)
        key = path.read_bytes().strip()
        if not _valid_key(key):
            raise KeyUnavailableError(f"{path} does not hold a valid encryption key")
        return key

    legacy = legacy_key_file()
    if legacy.exists():
        return _migrate_legacy(legacy, keychain_state)

    if keychain_state == "error":
        # The key may well be in the keychain; a new one would orphan it.
        raise KeyUnavailableError(
            "the keychain holding NOVA's encryption key could not be read; "
            "unlock it or set NOVA_ENCRYPTION_KEY"
        )

    key = Fernet.generate_key()
    location = _save_key(key, keychain_state)
    if location is None:
        # Another NOVA process may have created the key file a moment earlier.
        theirs = key_file().read_bytes().strip() if key_file().exists() else b""
        if _valid_key(theirs):
            return theirs
        raise KeyUnavailableError("could not store a new encryption key")
    logger.info("created an encryption key", location=location)
    return key


def _get_fernet() -> Fernet:
    """Return the process-wide Fernet instance (lazy init)."""
    global _fernet
    if _fernet is None:
        _fernet = Fernet(_load_or_create_key())
    return _fernet


def encrypt(value: str) -> str:
    """Encrypt a secret for storage.  Returns a urlsafe base64 string."""
    return _get_fernet().encrypt(value.encode()).decode()


def decrypt(value: str) -> str | None:
    """Decrypt a stored secret.

    Returns ``None`` when the ciphertext cannot be read -- because the key
    changed (the connection must then be re-authorized) or the key cannot be
    reached right now -- rather than crashing the request.
    """
    try:
        return _get_fernet().decrypt(value.encode()).decode()
    except (InvalidToken, ValueError, KeyUnavailableError) as exc:
        logger.warning("failed to decrypt stored secret", error=type(exc).__name__)
        return None

