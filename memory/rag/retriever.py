"""RAG retriever -- queries ChromaDB and formats results for the LLM.

Runs hybrid (embedding + keyword) search and formats the excerpts with
numbered source references the model is asked to cite.
"""

from __future__ import annotations

import structlog

from memory.rag.store import ChromaVectorStore

logger = structlog.stdlib.get_logger(__name__)


class RAGRetriever:
    """Query the knowledge base and format results for LLM consumption."""

    def __init__(self, vector_store: ChromaVectorStore) -> None:
        self._store = vector_store

    async def retrieve(self, query: str, k: int = 5) -> str:
        """Search the knowledge base and return formatted results.

        Parameters
        ----------
        query:
            The user's question or search query.
        k:
            Maximum number of chunks to return.

        Returns
        -------
        str:
            Formatted string with relevant document excerpts and sources,
            or a message indicating no results were found.
        """
        results = await self._store.hybrid_search(query, k=k)

        if not results:
            return "No relevant documents found in the knowledge base."

        parts: list[str] = []
        for i, item in enumerate(results, 1):
            meta = item["metadata"]
            doc_name = meta.get("document_name", "Unknown")
            where = f"p. {meta['page']}" if meta.get("page") else f"chunk {meta.get('chunk_index', '?')}"
            parts.append(f"[{i}] {doc_name}, {where}\n{item['content']}")

        header = (
            f"Found {len(results)} excerpt(s) from the user's documents. Answer "
            f"only from them, and cite each fact as [n] with the document name "
            f"(and page). If they do not contain the answer, say so.\n\n"
        )
        return header + "\n\n---\n\n".join(parts)

    async def retrieve_with_metadata(
        self, query: str, k: int = 5
    ) -> list[dict]:
        """Return raw search results with metadata (for API responses)."""
        return await self._store.hybrid_search(query, k=k)
