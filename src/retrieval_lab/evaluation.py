"""Run retrieval pipelines and record per-query observations."""

from datetime import UTC, datetime
from time import perf_counter

from retrieval_lab.chunking import chunk_document
from retrieval_lab.factory import PipelineFactory, prepare_pipelines
from retrieval_lab.manifest import fingerprint
from retrieval_lab.models import (
    BenchmarkConfig,
    Comparison,
    Document,
    Performance,
    QueryResult,
    Question,
    Report,
    Strategy,
)
from retrieval_lab.pipeline import Pipeline
from retrieval_lab.progress import Progress, silent
from retrieval_lab.statistics import confidence_intervals, latency_summary, mean_metrics, score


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
            latency = latency_summary([r.latency_ms for r in results if r.latency_ms is not None])
            stages = {
                stage: latency_summary([result.stage_ms[stage] for result in results])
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
                    metrics=mean_metrics(results),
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
