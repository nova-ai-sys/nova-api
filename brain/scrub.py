"""Keep secrets out of what NOVA writes into the brain.

The vault is plain text the user may sync or open anywhere, so anything shaped
like a credential is replaced in the text NOVA itself writes there: what it
learns from a conversation and what it reads out of a document.

What the user types into a note is theirs and is saved as written. So the
patterns here are precise rather than broad -- a known key prefix, or a
password word followed by something that looks like a password -- because a
rule loose enough to catch every secret also rewrote "the secret is that she
never liked him" and ``token = client.fetch_token(url)``.
"""

from __future__ import annotations

import re

REDACTED = "[redacted]"

_PATTERNS = [
    # Provider-prefixed keys and tokens.
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abpsr]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"\bya29\.[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\btvly-[A-Za-z0-9_\-]{16,}"),
    # JSON Web Tokens.
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    # PEM blocks.
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
    # Authorization headers.
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{16,}=*"),
    re.compile(r"(?i)\bbasic\s+[A-Za-z0-9+/]{16,}={0,2}"),
    # Stripe-style keys, Google refresh tokens.
    re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{10,}"),
    re.compile(r"(?<![A-Za-z0-9])1//[A-Za-z0-9_\-]{20,}"),
]

#: ``postgres://admin:S3cret@host``: the password part of a URL.
_URL_PASSWORD = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://[^\s/:@]+:)([^\s/@]{3,})(@)")

#: Something that could be a password: six or more characters with both a
#: letter and a digit. Ordinary words ("required", "practicar") are not.
_SECRET_VALUE = r"(?=[^\s\"',;]*\d)(?=[^\s\"',;]*[A-Za-z])[^\s\"',;]{6,}"

#: ``password: hunter2``, ``contraseña es Secreta123``, ``pwd=abc123``,
#: ``password hunter2secret``.
_PASSWORD = re.compile(
    r"(?i)\b(pass(?:word|wd)?|pwd|contrase[ñn]a)"
    r"(\s*(?:is|es)?\s*[:=]?\s*)[\"']?(" + _SECRET_VALUE + r")[\"']?"
)

#: ``api_key = "..."``, ``AWS_SECRET_ACCESS_KEY: ...``, ``client_secret=...``:
#: a setting whose name says it is a secret, given a long opaque value.
_SETTING = re.compile(
    r"(?i)\b([a-z0-9_\-]*(?:secret|token|api[_\-]?key|access[_\-]?key|private[_\-]?key)[a-z0-9_\-]*)"
    r"(\s*[:=]\s*)[\"']?((?=[A-Za-z0-9+/_\-]*\d)[A-Za-z0-9+/_\-]{16,}={0,2})[\"']?"
)


def scrub(text: str) -> str:
    """``text`` with anything that is clearly a credential replaced."""
    for pattern in _PATTERNS:
        text = pattern.sub(REDACTED, text)
    text = _URL_PASSWORD.sub(lambda m: f"{m.group(1)}{REDACTED}{m.group(3)}", text)
    text = _SETTING.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    return _PASSWORD.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
