from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Document:
    source: str
    content: str


@dataclass(frozen=True)
class SearchResult:
    source: str
    content: str
    score: float


class VectorStore(Protocol):
    def upsert(self, documents: Sequence[Document], embeddings: Sequence[Sequence[float]]) -> None: ...

    def search(self, embedding: Sequence[float], limit: int) -> list[SearchResult]: ...


def load_documents(directory: Path, chunk_size: int = 900) -> list[Document]:
    documents = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            for index, chunk in enumerate(split_text(text, chunk_size)):
                if chunk:
                    documents.append(Document(f"{path.name}#chunk-{index + 1}", chunk))
    return documents


def split_text(text: str, chunk_size: int = 900) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        while len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:chunk_size])
            paragraph = paragraph[chunk_size:]
        candidate = f"{current}\n{paragraph}" if current else paragraph
        if len(candidate) > chunk_size:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class SQLiteVectorStore:
    """Small persistent vector store for local, single-process development."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def upsert(self, documents: Sequence[Document], embeddings: Sequence[Sequence[float]]) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Each document must have one embedding")
        rows = []
        for document, embedding in zip(documents, embeddings):
            digest = hashlib.sha256(f"{document.source}\0{document.content}".encode()).hexdigest()
            rows.append((digest, document.source, document.content, json.dumps(embedding)))
        with self._connect() as connection:
            connection.executemany(
                """INSERT INTO chunks (id, source, content, embedding) VALUES (?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET source=excluded.source,
                     content=excluded.content, embedding=excluded.embedding""",
                rows,
            )

    def search(self, embedding: Sequence[float], limit: int) -> list[SearchResult]:
        if limit < 1:
            return []
        with self._connect() as connection:
            rows = connection.execute("SELECT source, content, embedding FROM chunks").fetchall()
        results = [
            SearchResult(source, content, _cosine_similarity(embedding, json.loads(vector)))
            for source, content, vector in rows
        ]
        return sorted(results, key=lambda result: result.score, reverse=True)[:limit]


class ChromaVectorStore:
    """Adapter for a local Chroma collection; no network server is created."""

    def __init__(self, path: Path, collection_name: str = "support-knowledge"):
        try:
            import chromadb
        except ImportError as error:
            raise RuntimeError(
                "Chroma is optional; install a security-reviewed chromadb release before selecting it."
            ) from error
        client = chromadb.PersistentClient(path=str(path))
        self.collection = client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, documents: Sequence[Document], embeddings: Sequence[Sequence[float]]) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Each document must have one embedding")
        ids = [
            hashlib.sha256(f"{doc.source}\0{doc.content}".encode()).hexdigest()
            for doc in documents
        ]
        if ids:
            self.collection.upsert(
                ids=ids,
                documents=[doc.content for doc in documents],
                metadatas=[{"source": doc.source} for doc in documents],
                embeddings=[list(vector) for vector in embeddings],
            )

    def search(self, embedding: Sequence[float], limit: int) -> list[SearchResult]:
        if limit < 1:
            return []
        matches = self.collection.query(
            query_embeddings=[list(embedding)],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(
                source=metadata["source"],
                content=content,
                score=max(-1.0, min(1.0, 1.0 - distance)),
            )
            for content, metadata, distance in zip(
                matches["documents"][0], matches["metadatas"][0], matches["distances"][0]
            )
        ]
