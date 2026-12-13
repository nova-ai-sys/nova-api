"""Token estimates for when a provider reports no usage.

The encoding is loaded once and cached. tiktoken downloads it on first use, so
offline (NOVA's normal habitat) that fails; the estimate then falls back to
about four characters per token, once, instead of warning on every call.
"""

from __future__ import annotations

from functools import lru_cache

import structlog

logger = structlog.stdlib.get_logger(__name__)


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        logger.info("tiktoken encoding unavailable, estimating tokens", error=str(exc))
        return None


def count_tokens_for_message(content: str) -> int:
    """Approximate token count of ``content``.

    cl100k is not the tokenizer of any local model, so this is an estimate
    either way; it is only used when the provider reported nothing.
    """
    encoding = _encoding()
    if encoding is None:
        return len(content) // 4
    return len(encoding.encode(content, disallowed_special=()))
