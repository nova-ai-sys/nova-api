"""The search index over the brain: derived data, never the source of truth.

Notes are cut into chunks and stored in a Chroma collection with their
embeddings; a BM25 index over the same chunks finds exact words. Everything
here can be deleted and rebuilt from the vault, and :meth:`BrainIndex.sync`
does just the changed part: it compares a hash of each file with the one it
indexed last and re-indexes only what differs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from typing import Any

import structlog

from brain.note import Note, NoteType
from brain.paths import index_root
from brain.vault import NoteNotFound, Vault
from memory.rag.keyword import BM25Index, reciprocal_rank_fusion

logger = structlog.stdlib.get_logger(__name__)

_COLLECTION = "nova_brain"
_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 150
#: Cosine distance beyond which a chunk is not offered on meaning alone.
#: Calibrated for nomic-embed-text: on-topic lands ~0.4-0.55, unrelated ~0.6+.
MAX_VECTOR_DISTANCE = 0.6
#: Notes that are always in the prompt are never recalled a second time.
ALWAYS_ON = (NoteType.PROFILE.value, NoteType.INSTRUCTIONS.value)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_text(text: str) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


class BrainIndex:
    """Hybrid (meaning plus keyword) search over the notes of a vault."""

    def __init__(self, vault: Vault | None = None, embeddings: Any = None) -> None:
        self.vault = vault or Vault()
        self._embeddings = embeddings
        self._root = index_root()
        self._state_file = self._root / "files.json"
        self._lock = asyncio.Lock()
        self._keyword: tuple[int, BM25Index, dict[str, dict[str, Any]]] | None = None
        self._open()

    def _open(self) -> None:
        import chromadb

        self._client = chromadb.PersistentClient(path=str(self._root / "chroma"))
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def _embedder(self) -> Any:
        if self._embeddings is not None:
            return self._embeddings
        from langchain_ollama import OllamaEmbeddings

        from agent.llm import get_ollama_base_url

        # Built per use: the Ollama URL can change in Settings at any time.
        return OllamaEmbeddings(model="nomic-embed-text", base_url=get_ollama_base_url())

    # ── State ────────────────────────────────────────────────────

    def _load_state(self) -> dict[str, str]:
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_state(self, state: dict[str, str]) -> None:
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self._state_file)

    # ── Writing ──────────────────────────────────────────────────

    async def sync(self) -> dict[str, int]:
        """Bring the index in line with the vault. Returns what changed."""
        async with self._lock:
            state = self._load_state()
            on_disk = set(self.vault.paths())
            changed = removed = 0

            for path in sorted(set(state) - on_disk):
                self._drop(path)
                del state[path]
                removed += 1

            for path in sorted(on_disk):
                try:
                    note = self.vault.read(path)
                except NoteNotFound:
                    continue
                digest = _digest(note.to_text())
                if state.get(path) == digest:
                    continue
                try:
                    await self._index(note)
                except Exception:
                    # Usually the embeddings model being unreachable. Leave the
                    # note unrecorded so the next sync tries it again.
                    logger.warning("brain note not indexed", path=path, exc_info=True)
                    continue
                state[path] = digest
                changed += 1

            if changed or removed:
                self._save_state(state)
                self._keyword = None
                logger.info("brain index synced", indexed=changed, removed=removed)
            return {"indexed": changed, "removed": removed, "notes": len(state)}

    async def rebuild(self) -> dict[str, int]:
        """Throw the index away and build it again from the vault."""
        async with self._lock:
            self._client.delete_collection(_COLLECTION)
            self._collection = self._client.get_or_create_collection(
                name=_COLLECTION, metadata={"hnsw:space": "cosine"}
            )
            self._state_file.unlink(missing_ok=True)
            self._keyword = None
        return await self.sync()

    async def _index(self, note: Note) -> None:
        self._drop(note.path)
        chunks = chunk_text(note.body)
        if not chunks:
            return
        # The title goes in front of each chunk for the embedding only, so a
        # short note is found by what it is about as well as by what it says.
        vectors = await self._embedder().aembed_documents(
            [f"{note.title}\n\n{chunk}" for chunk in chunks]
        )
        meta = {
            "path": note.path,
            "title": note.title,
            "type": note.type.value,
            "project": note.project or "",
        }
        self._collection.add(
            ids=[f"{note.path}#{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=vectors,
            metadatas=[{**meta, "chunk": i} for i in range(len(chunks))],
        )

    def _drop(self, path: str) -> None:
        self._collection.delete(where={"path": path})

    # ── Reading ──────────────────────────────────────────────────

    def count(self) -> int:
        return self._collection.count()

    def _keyword_index(self) -> tuple[BM25Index, dict[str, dict[str, Any]]]:
        count = self._collection.count()
        if self._keyword is None or self._keyword[0] != count:
            data = self._collection.get(include=["documents", "metadatas"])
            metas = dict(zip(data["ids"], data["metadatas"] or []))
            self._keyword = (count, BM25Index(data["ids"], data["documents"] or []), metas)
        return self._keyword[1], self._keyword[2]

    @staticmethod
    def _in_scope(meta: dict[str, Any], project: str | None, include_always_on: bool) -> bool:
        if not include_always_on and meta.get("type") in ALWAYS_ON:
            return False
        return meta.get("project", "") in ("", project or "")

    async def search(
        self,
        query: str,
        k: int = 5,
        project: str | None = None,
        max_distance: float = MAX_VECTOR_DISTANCE,
        min_keyword_coverage: float = 0.0,
        include_always_on: bool = False,
    ) -> list[dict[str, Any]]:
        """Chunks relevant to ``query``, best first.

        The scope is the global notes plus those of ``project``; another
        project's notes are never returned. If the embeddings model cannot be
        reached, the keyword half still answers.
        """
        query = (query or "").strip()
        if not query or self._collection.count() == 0:
            return []
        depth = max(k * 4, 20)

        vector: dict[str, dict[str, Any]] = {}
        try:
            embedding = await self._embedder().aembed_query(query)
            found = self._collection.query(
                query_embeddings=[embedding],
                n_results=min(depth * 3, self._collection.count()),
                include=["documents", "metadatas", "distances"],
            )
            for doc_id, doc, meta, dist in zip(
                found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0]
            ):
                if dist <= max_distance and self._in_scope(meta or {}, project, include_always_on):
                    vector[doc_id] = {"content": doc, "metadata": meta, "distance": dist}
        except Exception:
            logger.warning("brain vector search unavailable", exc_info=True)

        bm25, metas = self._keyword_index()
        keyword_ids = [
            doc_id
            for doc_id, _ in bm25.search(query, k=depth * 3, min_coverage=min_keyword_coverage)
            if self._in_scope(metas.get(doc_id) or {}, project, include_always_on)
        ]

        fused = reciprocal_rank_fusion([list(vector)[:depth], keyword_ids[:depth]])[:k]
        missing = [doc_id for doc_id in fused if doc_id not in vector]
        if missing:
            extra = self._collection.get(ids=missing, include=["documents", "metadatas"])
            for doc_id, doc, meta in zip(extra["ids"], extra["documents"], extra["metadatas"]):
                vector[doc_id] = {"content": doc, "metadata": meta or {}, "distance": None}

        results = []
        for doc_id in fused:
            hit = vector.get(doc_id)
            if hit is None:
                continue
            meta = hit["metadata"]
            results.append({
                "id": doc_id,
                "path": meta.get("path", ""),
                "title": meta.get("title", ""),
                "type": meta.get("type", "note"),
                "project": meta.get("project") or None,
                "content": hit["content"],
                "distance": hit["distance"],
            })
        return results

    def close(self) -> None:
        self._keyword = None

    def destroy(self) -> None:
        """Delete every derived file (used by tests and by a full reset)."""
        shutil.rmtree(self._root / "chroma", ignore_errors=True)
        self._state_file.unlink(missing_ok=True)
