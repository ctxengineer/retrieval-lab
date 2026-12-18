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
        self._chunks = chunks
        self._index = bm25s.BM25(method="lucene", k1=k1, b=b)
        self._index.index([tokenize(chunk.text) for chunk in chunks], show_progress=False)

    def search(self, query: str, *, top_k: int) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._index.get_scores(tokens)
        # Collapse before truncation so repeated matches cannot crowd out other documents.
        best: dict[str, SearchResult] = {}
        for index in scores.nonzero()[0]:
            chunk = self._chunks[index]
            score = float(scores[index])
            previous = best.get(chunk.document_id)
            if previous is None or score > previous.score:
                best[chunk.document_id] = SearchResult(
                    document_id=chunk.document_id, chunk_index=chunk.index, score=score
                )
        return sorted(best.values(), key=lambda hit: (-hit.score, hit.document_id))[:top_k]
