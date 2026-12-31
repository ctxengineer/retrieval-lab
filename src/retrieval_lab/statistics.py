"""Seeded query bootstrap for aggregate scores and paired changes."""

from collections.abc import Sequence
from math import isclose
from statistics import fmean

import numpy as np
from pydantic import BaseModel, Field

from retrieval_lab.models import Comparison, Interval, Metrics, QueryResult, Report, Strategy

_METRICS = ("recall", "mrr", "ndcg")


def mean_metrics(queries: Sequence[QueryResult]) -> Metrics:
    if not queries:
        raise ValueError("At least one query measurement is required")
    return Metrics(
        recall=fmean(q.metrics.recall for q in queries),
        mrr=fmean(q.metrics.mrr for q in queries),
        ndcg=fmean(q.metrics.ndcg for q in queries),
    )


def _validate_metrics(report: Report) -> None:
    # A paired interval and the point estimate must describe the same observations.
    means = mean_metrics(report.queries)
    for metric in _METRICS:
        saved = getattr(report.metrics, metric)
        if not 0 <= saved <= 1 or not isclose(
            saved, getattr(means, metric), rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(
                f"{report.strategy} aggregate {metric} does not match per-query measurements"
            )


def confidence_intervals(
    queries: Sequence[QueryResult],
    samples: int,
    seed: int,
    baseline: Sequence[QueryResult] | None = None,
) -> dict[str, Interval]:
    values = np.array([[q.metrics.recall, q.metrics.mrr, q.metrics.ndcg] for q in queries])
    if baseline is not None:
        # Resample paired differences, preserving the correlation between runs.
        reference = {q.question.id: q.metrics for q in baseline}
        if len(queries) != len(baseline) or set(reference) != {q.question.id for q in queries}:
            raise ValueError("Cannot pair different query IDs")
        aligned = [reference[q.question.id] for q in queries]
        values -= np.array([[m.recall, m.mrr, m.ndcg] for m in aligned])
    rng = np.random.default_rng(seed)
    means = np.empty((samples, len(_METRICS)))
    batch = max(1, 100_000 // len(values))
    for start in range(0, samples, batch):
        block = means[start : start + batch]
        indices = rng.integers(len(values), size=(len(block), len(values)))
        block[:] = values[indices].mean(axis=1)
    bounds = np.quantile(means, [0.025, 0.975], axis=0)
    return {
        name: Interval(low=float(bounds[0, i]), high=float(bounds[1, i]))
        for i, name in enumerate(_METRICS)
    }


class Difference(BaseModel):
    baseline: str
    candidate: str
    top_k: int
    delta: Metrics
    confidence_95: dict[str, Interval]
    p95_delta_ms: float | None
    index_delta_ms: float | None
    chunk_delta: int
    baseline_run: str | None
    candidate_run: str | None
    run_deltas: dict[str, float]
    baseline_cache: dict[str, int] | None = None
    candidate_cache: dict[str, int] | None = None
    warnings: list[str] = Field(default_factory=list[str])


def _cache(report: Report) -> dict[str, int] | None:
    if report.performance and (stats := report.performance.embeddings):
        return {"encoded": stats.encoded, "cached": stats.cached}
    return None


def _pairs(
    left: Report | Comparison,
    right: Report | Comparison,
    baseline_strategy: Strategy | None = None,
    candidate_strategy: Strategy | None = None,
) -> list[tuple[Report, Report]]:
    before = left.reports if isinstance(left, Comparison) else [left]
    after = right.reports if isinstance(right, Comparison) else [right]
    if baseline_strategy:
        before = [r for r in before if r.strategy == baseline_strategy]
    if candidate_strategy:
        after = [r for r in after if r.strategy == candidate_strategy]
    pairs = [(a, b) for a in before for b in after if a.strategy == b.strategy]
    if len(before) == len(after) == 1:
        pairs = [(before[0], after[0])]
    if not pairs:
        raise ValueError("No common strategies to compare")
    for a, b in pairs:
        if a.corpus_sha256 != b.corpus_sha256 or a.dataset_sha256 != b.dataset_sha256:
            raise ValueError("Comparisons require the same corpus and labeled dataset")
        if a.config.top_k != b.config.top_k:
            raise ValueError("Comparisons require the same top_k")
        ids = {q.question.id for q in a.queries}
        if (
            len(ids) != len(a.queries)
            or len(ids) != len(b.queries)
            or ids != {q.question.id for q in b.queries}
        ):
            raise ValueError("Comparisons require the same unique query IDs")
        _validate_metrics(a)
        _validate_metrics(b)
    return pairs


def _delta(a: Metrics, b: Metrics) -> Metrics:
    return Metrics(recall=b.recall - a.recall, mrr=b.mrr - a.mrr, ndcg=b.ndcg - a.ndcg)


class QueryDifference(BaseModel):
    baseline_strategy: Strategy
    candidate_strategy: Strategy
    before: QueryResult
    after: QueryResult
    delta: Metrics


def compare_queries(
    left: Report | Comparison,
    right: Report | Comparison,
    baseline_strategy: Strategy | None = None,
    candidate_strategy: Strategy | None = None,
) -> list[QueryDifference]:
    """Pair questions by ID, independently of the execution order."""
    changes: list[QueryDifference] = []
    for a, b in _pairs(left, right, baseline_strategy, candidate_strategy):
        candidates = {q.question.id: q for q in b.queries}
        for before in a.queries:
            after = candidates[before.question.id]
            changes.append(
                QueryDifference(
                    baseline_strategy=a.strategy,
                    candidate_strategy=b.strategy,
                    before=before,
                    after=after,
                    delta=_delta(before.metrics, after.metrics),
                )
            )
    return changes


def compare(
    left: Report | Comparison,
    right: Report | Comparison,
    baseline_strategy: Strategy | None = None,
    candidate_strategy: Strategy | None = None,
) -> list[Difference]:
    pairs = _pairs(left, right, baseline_strategy, candidate_strategy)
    resources: dict[str, float] = {}
    if left.run and right.run and not (baseline_strategy or candidate_strategy):
        resources = {
            "elapsed_s": right.run.elapsed_s - left.run.elapsed_s,
            "cpu_s": right.run.cpu_s - left.run.cpu_s,
            "embedding_tokens": right.run.embedding_tokens - left.run.embedding_tokens,
        }
        if left.run.compute_usd is not None and right.run.compute_usd is not None:
            resources["compute_usd"] = right.run.compute_usd - left.run.compute_usd
        if left.run.embedding_usd is not None and right.run.embedding_usd is not None:
            resources["embedding_usd"] = right.run.embedding_usd - left.run.embedding_usd
    changes: list[Difference] = []
    for a, b in pairs:
        timing_a, timing_b = a.performance, b.performance
        cache_a, cache_b = _cache(a), _cache(b)
        warnings: list[str] = []
        if cache_a and cache_b and cache_a != cache_b:
            warnings.append(
                "Embedding cache counts differ. Index time, run time and token costs "
                "include different amounts of encoding work."
            )
        changes.append(
            Difference(
                baseline_cache=cache_a,
                candidate_cache=cache_b,
                warnings=warnings,
                baseline=a.strategy,
                baseline_run=left.run.id if left.run else None,
                candidate_run=right.run.id if right.run else None,
                run_deltas=resources,
                chunk_delta=b.chunk_count - a.chunk_count,
                candidate=b.strategy,
                top_k=a.config.top_k,
                delta=_delta(a.metrics, b.metrics),
                confidence_95=confidence_intervals(
                    b.queries, b.config.bootstrap_samples, b.config.seed, a.queries
                ),
                p95_delta_ms=timing_b.p95_ms - timing_a.p95_ms if timing_a and timing_b else None,
                index_delta_ms=timing_b.index_ms - timing_a.index_ms
                if timing_a and timing_b
                else None,
            )
        )
    return changes
