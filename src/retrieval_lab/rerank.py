"""Cross-encoder scoring of the representative chunks from a fused ranking."""

from time import perf_counter
from typing import Protocol

from numpy import float32
from numpy.typing import NDArray

from retrieval_lab.errors import ModelLoadError
from retrieval_lab.models import Chunk, ModelStats, SearchResult

RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class _PairScorer(Protocol):
    def predict(
        self, pairs: list[tuple[str, str]], /, *, show_progress_bar: bool
    ) -> NDArray[float32]: ...


class CrossEncoderReranker:
    _model: _PairScorer

    def __init__(self, chunks: list[Chunk]) -> None:
        start = perf_counter()
        from sentence_transformers import CrossEncoder

        try:
            self._model = CrossEncoder(RERANKER, revision=RERANKER_REVISION, device="cpu")
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelLoadError(f"Cannot load {RERANKER} at {RERANKER_REVISION}: {exc}") from exc
        self.stats = ModelStats(
            model=RERANKER,
            revision=RERANKER_REVISION,
            device="cpu",
            load_ms=(perf_counter() - start) * 1000,
        )
        self._texts = {(chunk.document_id, chunk.index): chunk.text for chunk in chunks}

    def rerank(self, query: str, candidates: list[SearchResult]) -> list[SearchResult]:
        if not candidates:
            return []
        pairs = [(query, self._texts[hit.document_id, hit.chunk_index]) for hit in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)
        rescored = [
            hit.model_copy(update={"score": float(score)})
            for hit, score in zip(candidates, scores, strict=True)
        ]
        # Python's stable sort retains the fused order when the model gives equal scores.
        return sorted(rescored, key=lambda hit: -hit.score)
