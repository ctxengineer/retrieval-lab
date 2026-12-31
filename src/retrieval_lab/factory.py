"""Build shared indexes once per configuration and load the reranker on demand."""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from time import perf_counter

from retrieval_lab import storage
from retrieval_lab.models import (
    BenchmarkConfig,
    Chunk,
    EmbeddingStats,
    ModelStats,
    Question,
    Strategy,
)
from retrieval_lab.pipeline import Pipeline
from retrieval_lab.progress import Progress
from retrieval_lab.rerank import CrossEncoderReranker
from retrieval_lab.retrieval import BM25Retriever, Retriever
from retrieval_lab.vector import Encoder


@dataclass(frozen=True)
class PreparedPipeline:
    pipeline: Pipeline
    index_ms: float
    embeddings: EmbeddingStats | None
    reranker: ModelStats | None


type Build = Callable[[Strategy], PreparedPipeline]
type PipelineFactory = Callable[
    [list[Chunk], list[Question], BenchmarkConfig, list[Strategy], Progress],
    AbstractContextManager[Build],
]


@contextmanager
def prepare_pipelines(
    chunks: list[Chunk],
    questions: list[Question],
    config: BenchmarkConfig,
    strategies: list[Strategy],
    progress: Progress,
) -> Generator[Build]:
    sources: dict[str, Retriever] = {}
    build_ms: dict[str, float] = {}
    combined = "hybrid" in strategies or "rerank" in strategies
    if combined or "bm25" in strategies:
        progress("indexing BM25", 0, len(chunks))
        start = perf_counter()
        sources["bm25"] = BM25Retriever(chunks, k1=config.bm25_k1, b=config.bm25_b)
        build_ms["bm25"] = (perf_counter() - start) * 1000

    with ExitStack() as stack:
        embeddings = None
        if combined or "vector" in strategies:
            progress("loading encoder", 0, 0)
            encoder = Encoder()
            connection = stack.enter_context(storage.session())
            progress("indexing vectors", 0, len(chunks))
            start = perf_counter()
            vector = encoder.index(connection, chunks, progress)
            build_ms["vector"] = (perf_counter() - start) * 1000
            sources["vector"] = vector
            embeddings = vector.stats
            # Include the warm-up, but keep token counting out of timed searches.
            embeddings.query_tokens = encoder.count_tokens(
                [questions[0].query, *(q.query for q in questions)]
            )

        def build(strategy: Strategy) -> PreparedPipeline:
            selected = {strategy: sources[strategy]} if strategy in sources else sources
            reranker = None
            if strategy == "rerank":
                progress("loading reranker", 0, 0)
                reranker = CrossEncoderReranker(chunks)
            return PreparedPipeline(
                Pipeline(selected, config, reranker),
                sum(build_ms[name] for name in selected),
                embeddings if "vector" in selected else None,
                reranker.stats if reranker else None,
            )

        yield build
