"""Document-level metrics and the benchmark runner."""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from math import ceil, log2
from statistics import fmean, median
from time import perf_counter

from pydantic import BaseModel

from retrieval_lab.chunking import chunk_document
from retrieval_lab.factory import PipelineFactory, prepare_pipelines
from retrieval_lab.models import (
    BenchmarkConfig,
    Comparison,
    Document,
    Latency,
    Metrics,
    Performance,
    QueryResult,
    Question,
    Report,
    Strategy,
)
from retrieval_lab.pipeline import Pipeline
from retrieval_lab.progress import Progress, silent
from retrieval_lab.statistics import confidence_intervals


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


def evaluate(
    pipeline: Pipeline, questions: list[Question], strategy: Strategy, progress: Progress
) -> list[QueryResult]:
    progress(f"{strategy} warm-up", 0, 0)
    pipeline.search(questions[0].query)  # Untimed warm-up for each strategy.
    results: list[QueryResult] = []
    for n, question in enumerate(questions, 1):
        start = perf_counter()
        search = pipeline.search(question.query)
        latency_ms = (perf_counter() - start) * 1000
        metrics = score(
            question, [hit.document_id for hit in search.hits], top_k=pipeline.config.top_k
        )
        results.append(
            QueryResult(
                question=question,
                hits=search.hits,
                relevant_stages=search.trace(question),
                metrics=metrics,
                latency_ms=latency_ms,
                stage_ms=search.stage_ms,
            )
        )
        progress(f"{strategy} queries", n, len(questions))
    return results


def fingerprint(records: Sequence[BaseModel]) -> str:
    digest = hashlib.sha256()
    for record in records:
        line = json.dumps(
            record.model_dump(
                mode="json", exclude={"section_starts"} if isinstance(record, Document) else set()
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
        digest.update((line + "\n").encode())
    return digest.hexdigest()


def _latency(samples: list[float]) -> Latency:
    samples.sort()
    return Latency(p50_ms=median(samples), p95_ms=samples[ceil(len(samples) * 0.95) - 1])


def benchmark(
    documents: list[Document],
    questions: list[Question],
    config: BenchmarkConfig,
    strategies: list[Strategy],
    progress: Progress = silent,
    *,
    factory: PipelineFactory = prepare_pipelines,
) -> Report | Comparison:
    config.validate_for(strategies)
    if not questions:
        raise ValueError("At least one question is required")
    progress("chunking documents", 0, len(documents))
    documents = sorted(documents, key=lambda doc: doc.id)
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, config)]
    corpus_sha256 = fingerprint(documents)
    dataset_sha256 = fingerprint(questions)
    reports: list[Report] = []
    with factory(chunks, questions, config, strategies, progress) as build:
        for strategy in strategies:
            prepared = build(strategy)
            results = evaluate(prepared.pipeline, questions, strategy, progress)
            latency = _latency([r.latency_ms for r in results if r.latency_ms is not None])
            stages = {
                stage: _latency([result.stage_ms[stage] for result in results])
                for stage in results[0].stage_ms
            }
            reports.append(
                Report(
                    created_at=datetime.now(UTC),
                    strategy=strategy,
                    config=config,
                    corpus_sha256=corpus_sha256,
                    dataset_sha256=dataset_sha256,
                    document_count=len(documents),
                    chunk_count=len(chunks),
                    metrics=Metrics(
                        recall=fmean(result.metrics.recall for result in results),
                        mrr=fmean(result.metrics.mrr for result in results),
                        ndcg=fmean(result.metrics.ndcg for result in results),
                    ),
                    performance=Performance(
                        index_ms=prepared.index_ms,
                        p50_ms=latency.p50_ms,
                        p95_ms=latency.p95_ms,
                        stages=stages,
                        embeddings=prepared.embeddings,
                        reranker=prepared.reranker,
                    ),
                    queries=results,
                    confidence_95=confidence_intervals(
                        results, config.bootstrap_samples, config.seed
                    ),
                )
            )
    return reports[0] if len(reports) == 1 else Comparison(reports=reports)
