"""ChromaDB vector store wrapper for the RAG pipeline.

Uses ``chromadb.PersistentClient`` for local persistence and
``OllamaEmbeddings`` (nomic-embed-text) for embedding generation.
"""

from __future__ import annotations

import os
from typing import Any

import chromadb
import structlog
from langchain_ollama import OllamaEmbeddings

from memory.rag.keyword import BM25Index, reciprocal_rank_fusion

logger = structlog.stdlib.get_logger(__name__)

#: Chunks further than this (cosine distance) are not offered on the strength
#: of the embedding alone; they can still come back through a keyword match.
_MAX_VECTOR_DISTANCE = 0.65

#: The BM25 index, rebuilt when the collection's size changes. Module-level
#: because a store object is created per tool call.
_keyword_cache: dict[str, tuple[int, BM25Index]] = {}

_COLLECTION_NAME = "nova_documents"
_DEFAULT_PERSIST_DIR = os.path.join("data", "chroma")


class ChromaVectorStore:
    """Manages ChromaDB collection for RAG document chunks."""

    def __init__(self, persist_dir: str | None = None) -> None:
        self._persist_dir = persist_dir or os.getenv(
            "CHROMA_PERSIST_DIR", _DEFAULT_PERSIST_DIR
        )
        self._client = chromadb.PersistentClient(path=self._persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings = self._ollama_embeddings()
        logger.info(
            "ChromaDB store initialized",
            persist_dir=self._persist_dir,
            collection=_COLLECTION_NAME,
        )

    @staticmethod
    def _ollama_embeddings() -> OllamaEmbeddings:
        from agent.llm import get_ollama_base_url

        return OllamaEmbeddings(model="nomic-embed-text", base_url=get_ollama_base_url())

    def _current_embeddings(self):
        """The embedder, rebuilt if the Ollama URL changed in Settings.

        The store is cached for the life of the process, so the URL it was
        built with would otherwise stick. Anything that is not an
        OllamaEmbeddings (a test double) is used as is.
        """
        if isinstance(self._embeddings, OllamaEmbeddings):
            from agent.llm import get_ollama_base_url

            if self._embeddings.base_url != get_ollama_base_url():
                self._embeddings = self._ollama_embeddings()
        return self._embeddings

    # ── Write ────────────────────────────────────────────────────

    async def add_documents(
        self,
        chunks: list[str],
        metadatas: list[dict[str, Any]],
        ids: list[str],
    ) -> None:
        """Add document chunks with embeddings to the collection."""
        embeddings = await self._current_embeddings().aembed_documents(chunks)
        self._collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info("added chunks to ChromaDB", count=len(chunks))

    # ── Read ─────────────────────────────────────────────────────

    async def similarity_search(
        self, query: str, k: int = 5
    ) -> list[dict[str, Any]]:
        """Query the collection and return the top-k relevant chunks.

        Returns a list of dicts with ``content``, ``metadata``, and ``distance``.
        """
        query_embedding = await self._current_embeddings().aembed_query(query)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        items: list[dict[str, Any]] = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        ids = results.get("ids", [[]])[0]
        for doc_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            items.append({
                "id": doc_id,
                "content": doc,
                "metadata": meta or {},
                "distance": dist,
            })

        return items

    def _keyword_index(self) -> BM25Index:
        count = self._collection.count()
        cached = _keyword_cache.get(self._persist_dir)
        if cached and cached[0] == count:
            return cached[1]
        data = self._collection.get(include=["documents"])
        index = BM25Index(data["ids"], data["documents"] or [])
        _keyword_cache[self._persist_dir] = (count, index)
        return index

    async def hybrid_search(
        self,
        query: str,
        k: int = 5,
        max_distance: float = _MAX_VECTOR_DISTANCE,
        min_keyword_coverage: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Vector and keyword search fused with reciprocal rank fusion.

        Each side contributes a deeper list than ``k`` so a chunk that is,
        say, third by meaning and first by keyword can still win. Vector hits
        beyond ``max_distance`` and keyword hits covering less than
        ``min_keyword_coverage`` of the query's terms are left out.
        """
        depth = max(k * 4, 20)
        vector_hits = await self.similarity_search(query, k=depth)
        vector_ids = [h["id"] for h in vector_hits if h["distance"] <= max_distance]
        keyword_ids = [
            doc_id
            for doc_id, _ in self._keyword_index().search(
                query, k=depth, min_coverage=min_keyword_coverage
            )
        ]

        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])[:k]
        if not fused:
            return []
        known = {h["id"]: h for h in vector_hits}
        missing = [doc_id for doc_id in fused if doc_id not in known]
        if missing:
            extra = self._collection.get(ids=missing, include=["documents", "metadatas"])
            for doc_id, doc, meta in zip(extra["ids"], extra["documents"], extra["metadatas"]):
                known[doc_id] = {"id": doc_id, "content": doc, "metadata": meta or {}, "distance": None}
        return [known[doc_id] for doc_id in fused if doc_id in known]

    # ── Delete ───────────────────────────────────────────────────

    def delete_by_document_id(self, document_id: str) -> None:
        """Delete all chunks belonging to a specific document."""
        self._collection.delete(where={"document_id": document_id})
        logger.info("deleted chunks from ChromaDB", document_id=document_id)

    # ── Info ─────────────────────────────────────────────────────

    def count(self) -> int:
        """Return total number of chunks in the collection."""
        return self._collection.count()

    def is_healthy(self) -> bool:
        """Check if the ChromaDB collection is accessible."""
        try:
            self._collection.count()
            return True
        except Exception:
            return False
