"""Keep secrets out of the brain.

The vault is plain text the user may sync or open anywhere, so anything shaped
like a credential is replaced before a note is written. The patterns are
deliberately broad: a redacted invoice number is a nuisance, a leaked token is
not recoverable.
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
]

#: ``password: hunter2``, ``api_key = "..."``, ``contraseña es ...``.
_ASSIGNMENT = re.compile(
    r"(?i)\b(pass(?:word|wd)?|contrase[ñn]a|clave|secret|token|api[_\- ]?key|client[_\- ]?secret)"
    r"(\s*(?:is|es|=|:)\s*)[\"']?([^\s\"',;]{4,})[\"']?"
)


def scrub(text: str) -> str:
    """``text`` with anything that looks like a credential replaced."""
    for pattern in _PATTERNS:
        text = pattern.sub(REDACTED, text)
    return _ASSIGNMENT.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
