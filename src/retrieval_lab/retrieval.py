"""Document retrieval using the highest scoring chunk of each document."""

from typing import Protocol

import bm25s

from retrieval_lab.ingestion import tokenize
from retrieval_lab.models import Chunk, SearchResult


class Retriever(Protocol):
    def search(self, query: str, *, top_k: int) -> list[SearchResult]:
        """Return at most top_k distinct documents, best match first."""
        ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], *, k1: float, b: float) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty collection")
        # Stable score sorting now also breaks ties by document ID and earliest chunk.
        self._chunks = sorted(chunks, key=lambda c: (c.document_id, c.index))
        self._index = bm25s.BM25(method="lucene", k1=k1, b=b)
        self._index.index([tokenize(chunk.text) for chunk in self._chunks], show_progress=False)

    def search(self, query: str, *, top_k: int) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._index.get_scores(tokens)
        # Rank matching chunks once and materialize at most top_k Pydantic records.
        matches = scores.nonzero()[0]
        order = (-scores[matches]).argsort(kind="stable")
        seen: set[str] = set()
        hits: list[SearchResult] = []
        for position in order:
            index = int(matches[position])
            chunk = self._chunks[index]
            if chunk.document_id in seen:
                continue
            seen.add(chunk.document_id)
            hits.append(
                SearchResult(
                    document_id=chunk.document_id,
                    chunk_index=chunk.index,
                    score=float(scores[index]),
                )
            )
            if len(hits) == top_k:
                break
        return hits
