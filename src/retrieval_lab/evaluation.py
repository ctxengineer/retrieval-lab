"""Document-level metrics and the benchmark runner."""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from math import log2
from statistics import fmean

from pydantic import BaseModel

from retrieval_lab.ingestion import chunk_document
from retrieval_lab.models import BenchmarkConfig, Document, Metrics, QueryResult, Question, Report
from retrieval_lab.retrieval import BM25Retriever, Retriever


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


def evaluate(retriever: Retriever, questions: list[Question], *, top_k: int) -> list[QueryResult]:
    results = []
    for question in questions:
        hits = retriever.search(question.query, top_k=top_k)
        metrics = score(question, [hit.document_id for hit in hits], top_k=top_k)
        results.append(QueryResult(question=question, hits=hits, metrics=metrics))
    return results


def _fingerprint(records: Sequence[BaseModel]) -> str:
    digest = hashlib.sha256()
    for record in records:
        line = json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        digest.update((line + "\n").encode())
    return digest.hexdigest()


def benchmark(
    documents: list[Document], questions: list[Question], config: BenchmarkConfig
) -> Report:
    if not questions:
        raise ValueError("At least one question is required")
    documents = sorted(documents, key=lambda doc: doc.id)
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, config)]
    results = evaluate(BM25Retriever(chunks), questions, top_k=config.top_k)
    return Report(
        created_at=datetime.now(UTC),
        config=config,
        corpus_sha256=_fingerprint(documents),
        dataset_sha256=_fingerprint(questions),
        document_count=len(documents),
        chunk_count=len(chunks),
        metrics=Metrics(
            recall=fmean(result.metrics.recall for result in results),
            mrr=fmean(result.metrics.mrr for result in results),
            ndcg=fmean(result.metrics.ndcg for result in results),
        ),
        queries=results,
    )
