"""Exact cosine search over a per-run chunk map and a persistent embedding cache."""

import hashlib
from dataclasses import dataclass
from itertools import batched
from time import perf_counter
from typing import Protocol

from numpy import float32
from numpy.typing import NDArray
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Column, Connection, Integer, MetaData, Table, Text, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.schema import CreateTable

from retrieval_lab.errors import ModelLoadError, StorageError
from retrieval_lab.models import Chunk, EmbeddingStats, SearchResult
from retrieval_lab.progress import Progress, silent

ENCODER = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
ENCODER_REVISION = "b207367332321f8e44f96e224ef15bc607f4dbf0"

_embeddings = Table(
    "lab_embeddings",
    MetaData(),
    Column("key", Text, primary_key=True),
    Column("embedding", VECTOR(384), nullable=False),
)
_chunks = Table(
    "lab_search_chunks",
    MetaData(),
    Column("document_id", Text, nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("key", Text, nullable=False),
    prefixes=["TEMPORARY"],
    postgresql_on_commit="PRESERVE ROWS",
)


def _key(content: str) -> str:
    return hashlib.sha256(f"{ENCODER}@{ENCODER_REVISION}\0{content}".encode()).hexdigest()


class _Tokenizer(Protocol):
    def __call__(
        self, texts: list[str], /, *, truncation: bool, max_length: int, return_length: bool
    ) -> dict[str, list[int]]: ...


class _TextEncoder(Protocol):
    def encode(
        self,
        inputs: str | list[str],
        /,
        *,
        batch_size: int = 32,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> NDArray[float32]: ...


class Encoder:
    _model: _TextEncoder
    _tokenizer: _Tokenizer

    def __init__(self) -> None:
        start = perf_counter()
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(ENCODER, revision=ENCODER_REVISION, device="cpu")
            self._model = model
            self._tokenizer = model.tokenizer
            self._max_length = model.max_seq_length or 512
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelLoadError(f"Cannot load {ENCODER} at {ENCODER_REVISION}: {exc}") from exc
        self._load_ms = (perf_counter() - start) * 1000

    def count_tokens(self, inputs: list[str]) -> int:
        total = 0
        for batch in batched(inputs, 256, strict=False):
            encoding = self._tokenizer(
                list(batch), truncation=True, max_length=self._max_length, return_length=True
            )
            total += sum(encoding["length"])
        return total

    def index(
        self, conn: Connection, chunks: list[Chunk], progress: Progress = silent
    ) -> "VectorRetriever":
        if not chunks:
            raise ValueError("Cannot index an empty collection")
        texts: dict[str, str] = {}
        rows: list[dict[str, str | int]] = []
        for chunk in chunks:
            key = _key(chunk.text)
            texts[key] = chunk.text
            rows.append({"document_id": chunk.document_id, "chunk_index": chunk.index, "key": key})
        with conn.begin():
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public"))
            except DBAPIError as exc:
                raise StorageError(
                    "Cannot enable pgvector. Use the Compose database or have an administrator "
                    "install the vector extension in PostgreSQL."
                ) from exc

            conn.execute(CreateTable(_embeddings, if_not_exists=True))
            conn.execute(CreateTable(_chunks))
            conn.execute(_chunks.insert(), rows)
            missing = conn.scalars(
                select(_chunks.c.key)
                .outerjoin(_embeddings, _chunks.c.key == _embeddings.c.key)
                .where(_embeddings.c.key.is_(None))
                .distinct()
                .order_by(_chunks.c.key)
            ).all()
            conn.execute(text("ANALYZE lab_search_chunks"))

        index_tokens = 0
        progress("embedding uncached chunks", 0, len(missing))
        for n, keys in enumerate(batched(missing, 256, strict=False), 1):
            index_tokens += self.count_tokens([texts[key] for key in keys])
            vectors = self._model.encode(
                [texts[key] for key in keys],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            # Commit each cache batch before starting the next CPU-bound inference.
            with conn.begin():
                conn.execute(
                    insert(_embeddings).on_conflict_do_nothing(),
                    [{"key": key, "embedding": v} for key, v in zip(keys, vectors, strict=True)],
                )

            progress("embedding uncached chunks", min(n * 256, len(missing)), len(missing))
        stats = EmbeddingStats(
            model=ENCODER,
            revision=ENCODER_REVISION,
            device="cpu",
            load_ms=self._load_ms,
            encoded=len(missing),
            cached=len(texts) - len(missing),
            index_tokens=index_tokens,
        )

        # Each SELECT is independent. Never keep a read transaction open between queries.
        return VectorRetriever(
            conn.execution_options(isolation_level="AUTOCOMMIT"),
            self._model,
            len({chunk.document_id for chunk in chunks}) == len(chunks),
            stats,
        )


@dataclass(frozen=True)
class VectorRetriever:
    _connection: Connection
    _model: _TextEncoder
    _single_chunk: bool
    stats: EmbeddingStats

    def search(self, query: str, *, top_k: int) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        vector = self._model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        distance = _embeddings.c.embedding.cosine_distance(vector)
        # With one chunk per document, ordering the exact distances already deduplicates.
        # Avoid a full window sort over the corpus for title and other short-text datasets.
        columns = [_chunks.c.document_id, _chunks.c.chunk_index, distance.label("distance")]
        join = _chunks.join(_embeddings, _chunks.c.key == _embeddings.c.key)
        if self._single_chunk:
            statement = (
                select(*columns)
                .select_from(join)
                .order_by(distance, _chunks.c.document_id.collate("C"))
            )
        else:
            position = (
                func.row_number()
                .over(
                    partition_by=_chunks.c.document_id, order_by=(distance, _chunks.c.chunk_index)
                )
                .label("position")
            )
            ranked = select(*columns, position).select_from(join).subquery()
            statement = (
                select(ranked)
                .where(ranked.c.position == 1)
                .order_by(ranked.c.distance, ranked.c.document_id.collate("C"))
            )
        statement = statement.limit(top_k)
        return [
            SearchResult(
                document_id=row.document_id, chunk_index=row.chunk_index, score=1 - row.distance
            )
            for row in self._connection.execute(statement)
        ]
