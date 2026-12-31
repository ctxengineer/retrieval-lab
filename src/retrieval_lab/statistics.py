"""Score rankings, validate measurements and bootstrap paired changes."""

from collections.abc import Sequence
from math import ceil, isclose, isfinite, log2
from statistics import fmean, median

import numpy as np
from pydantic import BaseModel, Field

from retrieval_lab.manifest import fingerprint
from retrieval_lab.models import (
    Comparison,
    Interval,
    Latency,
    Metrics,
    QueryResult,
    Question,
    Report,
    Strategy,
)

_METRICS = ("recall", "mrr", "ndcg")


def _dcg(grades: list[int]) -> float:
    return sum(grade / log2(rank + 1) for rank, grade in enumerate(grades, start=1))


def score(question: Question, ranking: list[str], *, top_k: int) -> Metrics:
    """Use binary relevance for recall and reciprocal rank, and linear gain for nDCG."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    labels = question.relevance
    unique = list(dict.fromkeys(ranking))[:top_k]
    grades = [labels.get(doc_id, 0) for doc_id in unique]
    relevant_ranks = [rank for rank, grade in enumerate(grades, start=1) if grade > 0]
    ideal = sorted(labels.values(), reverse=True)[:top_k]
    return Metrics(
        recall=len(relevant_ranks) / sum(grade > 0 for grade in labels.values()),
        mrr=1 / relevant_ranks[0] if relevant_ranks else 0.0,
        ndcg=_dcg(grades) / _dcg(ideal),
    )


def latency_summary(samples: list[float]) -> Latency:
    if not samples or any(t < 0 or not isfinite(t) for t in samples):
        raise ValueError("Latency measurements must be finite, nonnegative and nonempty")
    samples.sort()
    return Latency(p50_ms=median(samples), p95_ms=samples[ceil(len(samples) * 0.95) - 1])


def mean_metrics(queries: Sequence[QueryResult]) -> Metrics:
    if not queries:
        raise ValueError("At least one query measurement is required")
    return Metrics(
        recall=fmean(q.metrics.recall for q in queries),
        mrr=fmean(q.metrics.mrr for q in queries),
        ndcg=fmean(q.metrics.ndcg for q in queries),
    )


def _validate_scores(saved: Metrics, expected: Metrics, context: str) -> None:
    for metric in _METRICS:
        value = getattr(saved, metric)
        if not 0 <= value <= 1 or not isclose(
            value, getattr(expected, metric), rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"{context} {metric} does not match the underlying measurements")


def _validate_latency(saved: Latency, samples: list[float], context: str) -> None:
    if not (0 <= saved.p50_ms <= saved.p95_ms and isfinite(saved.p95_ms)):
        raise ValueError(f"{context} has invalid latency percentiles")
    observed = latency_summary(samples)
    for key in ("p50_ms", "p95_ms"):
        if not isclose(getattr(saved, key), getattr(observed, key), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{context} {key} does not match per-query timings")


def validate_metrics(report: Report) -> None:
    """Reconstruct the measurements used for comparisons from the saved observations."""
    rows = report.queries
    if fingerprint([row.question for row in rows]) != report.dataset_sha256:
        raise ValueError(f"{report.strategy} questions do not match the dataset fingerprint")
    if len({row.question.id for row in rows}) != len(rows):
        raise ValueError("Each query ID must be unique")
    for row in rows:
        context = f"{report.strategy} query {row.question.id}"
        ranking = [hit.document_id for hit in row.hits]
        if len(ranking) > report.config.top_k or len(set(ranking)) != len(ranking):
            raise ValueError(f"{context} must contain at most top_k distinct hits")
        expected = score(row.question, ranking, top_k=report.config.top_k)
        _validate_scores(row.metrics, expected, context)
    _validate_scores(report.metrics, mean_metrics(rows), f"{report.strategy} aggregate")

    timing = report.performance
    expected_stages = {
        "bm25": {"bm25"},
        "vector": {"vector"},
        "hybrid": {"bm25", "vector", "fusion"},
        "rerank": {"bm25", "vector", "fusion", "rerank"},
    }[report.strategy]
    if timing.stages.keys() != expected_stages or any(
        row.stage_ms.keys() != expected_stages for row in rows
    ):
        raise ValueError(f"{report.strategy} has inconsistent stage measurements")
    _validate_latency(timing, [row.latency_ms for row in rows], report.strategy)
    for name, stage in timing.stages.items():
        samples = [row.stage_ms[name] for row in rows]
        _validate_latency(stage, samples, f"{report.strategy} stage {name}")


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


def require_distinct_runs(runs: Sequence[Report | Comparison]) -> None:
    ids: set[str] = set()
    for run in runs:
        if not run.run or not run.run.id:
            raise ValueError("A run ID is required for each measurement")
        if run.run.id in ids:
            raise ValueError("Use distinct runs for independent measurements")
        ids.add(run.run.id)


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
        validate_metrics(a)
        validate_metrics(b)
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
