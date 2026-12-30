"""Combine document rankings and measure the cost of each retrieval stage."""

from dataclasses import dataclass
from time import perf_counter

from retrieval_lab.models import BenchmarkConfig, Question, SearchResult, StageRank
from retrieval_lab.rerank import CrossEncoderReranker
from retrieval_lab.retrieval import Retriever


def reciprocal_rank_fusion(
    bm25: list[SearchResult], vector: list[SearchResult], *, k: int
) -> list[SearchResult]:
    # Each retriever already returns one chunk per document. Use the chunk from
    # the better source rank, preferring the earlier chunk for equal ranks.
    ranks: dict[str, dict[str, int]] = {}
    scores: dict[str, dict[str, float]] = {}
    representatives: dict[str, tuple[int, int]] = {}
    for source, hits in (("bm25", bm25), ("vector", vector)):
        for rank, hit in enumerate(hits, start=1):
            doc_id = hit.document_id
            ranks.setdefault(doc_id, {})[source] = rank
            scores.setdefault(doc_id, {})[source] = hit.score
            candidate = (rank, hit.chunk_index)
            representatives[doc_id] = min(representatives.get(doc_id, candidate), candidate)

    fused = [
        SearchResult(
            document_id=doc_id,
            chunk_index=representatives[doc_id][1],
            score=sum(1 / (k + rank) for rank in sources.values()),
            bm25_rank=sources.get("bm25"),
            vector_rank=sources.get("vector"),
            bm25_score=scores[doc_id].get("bm25"),
            vector_score=scores[doc_id].get("vector"),
        )
        for doc_id, sources in ranks.items()
    ]
    fused.sort(key=lambda hit: (-hit.score, hit.document_id))
    for rank, hit in enumerate(fused, start=1):
        hit.hybrid_rank = rank
    return fused


@dataclass
class Search:
    hits: list[SearchResult]
    stage_ms: dict[str, float]
    rankings: dict[str, list[SearchResult]]

    def trace(self, question: Question) -> dict[str, dict[str, StageRank]]:
        """Retain only judged positives, after timing and without affecting retrieval."""
        relevant: dict[str, dict[str, StageRank]] = {
            key: {} for key, grade in question.relevance.items() if grade > 0
        }
        for stage, ranking in (self.rankings | {"final": self.hits}).items():
            found = {
                hit.document_id: (rank, hit.score)
                for rank, hit in enumerate(ranking, 1)
                if hit.document_id in relevant
            }
            for key, path in relevant.items():
                if key in found:
                    rank, score = found[key]
                    path[stage] = StageRank(
                        status="ranked", depth=len(ranking), rank=rank, score=score
                    )
                else:
                    path[stage] = StageRank(
                        status="outside_cutoff" if stage == "final" else "outside_pool",
                        depth=len(ranking),
                    )
        return relevant


@dataclass
class Pipeline:
    sources: dict[str, Retriever]
    config: BenchmarkConfig
    reranker: CrossEncoderReranker | None = None

    def search(self, query: str) -> Search:
        config = self.config
        hybrid = len(self.sources) > 1
        depth = config.candidate_count if hybrid else config.top_k
        stages: dict[str, float] = {}
        rankings: dict[str, list[SearchResult]] = {}
        for name, source in self.sources.items():
            start = perf_counter()
            rankings[name] = source.search(query, top_k=depth)
            stages[name] = (perf_counter() - start) * 1000
        if not hybrid:
            return Search(next(iter(rankings.values())), stages, rankings)

        start = perf_counter()
        hits = reciprocal_rank_fusion(rankings["bm25"], rankings["vector"], k=config.rrf_k)
        stages["fusion"] = (perf_counter() - start) * 1000
        rankings["fusion"] = hits
        if self.reranker:
            start = perf_counter()
            hits = self.reranker.rerank(query, hits[: config.rerank_count])
            stages["rerank"] = (perf_counter() - start) * 1000
            rankings["rerank"] = hits
        return Search(hits[: config.top_k], stages, rankings)
