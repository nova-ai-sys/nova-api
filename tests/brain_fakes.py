"""Test doubles for the brain: embeddings without a model."""

from __future__ import annotations

import hashlib
import math

from memory.rag.keyword import tokenize

_DIM = 96


class FakeEmbeddings:
    """Bag-of-words vectors: texts sharing words are close, others are not."""

    def __init__(self) -> None:
        self.calls = 0
        self.fail = False

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * _DIM
        for token in tokenize(text):
            slot = int(hashlib.md5(token.encode()).hexdigest(), 16) % _DIM
            vector[slot] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise ConnectionError("embeddings model unreachable")
        self.calls += len(texts)
        return [self._vector(t) for t in texts]

    async def aembed_query(self, text: str) -> list[float]:
        if self.fail:
            raise ConnectionError("embeddings model unreachable")
        return self._vector(text)


class FakeLLM:
    """A model that answers with the queued texts, recording what it was asked."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def ainvoke(self, messages, **_kwargs):
        from langchain_core.messages import AIMessage

        self.prompts.append(messages[-1].content)
        reply = self.replies.pop(0) if len(self.replies) > 1 else (self.replies[0] if self.replies else "{}")
        return AIMessage(content=reply)
