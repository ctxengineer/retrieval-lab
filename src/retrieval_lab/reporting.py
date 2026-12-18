"""Terminal views for benchmark summaries and individual query rankings."""

from rich.console import Console
from rich.table import Column, Table
from rich.text import Text

from retrieval_lab.models import QueryResult, Report, Strategy


def show_reports(reports: list[Report]) -> None:
    first = reports[0]
    k = first.config.top_k
    table = Table(
        "Strategy",
        f"Recall@{k}",
        f"MRR@{k}",
        f"NDCG@{k}",
        "Index ms",
        "P50 ms",
        "P95 ms",
        title=(
            f"{first.document_count} documents · {first.chunk_count} chunks · "
            f"{len(first.queries)} queries"
        ),
    )
    console = Console(markup=False, highlight=False)
    for report in reports:
        metrics = report.metrics
        timing = report.performance
        table.add_row(
            report.strategy.upper(),
            f"{metrics.recall:.4f}",
            f"{metrics.mrr:.4f}",
            f"{metrics.ndcg:.4f}",
            f"{timing.index_ms:.2f}" if timing else "—",
            f"{timing.p50_ms:.2f}" if timing else "—",
            f"{timing.p95_ms:.2f}" if timing else "—",
        )
    console.print(table)
    timings = [r.performance for r in reports if r.performance]
    embeddings = next((t.embeddings for t in timings if t.embeddings), None)
    reranker = next((t.reranker for t in timings if t.reranker), None)
    if any(r.strategy in {"hybrid", "rerank"} for r in reports):
        config = first.config
        console.print(
            f"Fusion uses up to {config.candidate_count} hits per source with RRF k={config.rrf_k}"
        )
        if reranker:
            console.print(f"Reranking depth · {config.rerank_count}")
        for report in reports:
            if report.performance and len(report.performance.stages) > 1:
                stages = ", ".join(
                    f"{name} {timing.p95_ms:.2f}"
                    for name, timing in report.performance.stages.items()
                )
                console.print(f"{report.strategy.upper()} stage P95 (ms) · {stages}")
    for model in (embeddings, reranker):
        if model:
            console.print(f"{model.model} ({model.device}) loaded in {model.load_ms:.0f} ms")
    if embeddings:
        console.print(
            f"Unique chunk embeddings · {embeddings.encoded} new, {embeddings.cached} cached"
        )


def show_query(matches: dict[Strategy, QueryResult]) -> None:
    question = next(iter(matches.values())).question
    console = Console(markup=False, highlight=False)
    console.print(f"{question.id} · {question.query}", style="bold")
    expected = [f"{doc} ({grade})" for doc, grade in question.relevance.items() if grade > 0]
    console.print("Relevant documents (grade) · " + ", ".join(expected))
    table = Table(
        "Strategy",
        "#",
        Column("Document", overflow="fold"),
        "Chunk",
        "Grade",
        "Score",
        "BM25/Vec/RRF",
    )
    for name, result in matches.items():
        if not result.hits:
            table.add_row(name.upper(), "—", "No matches")
        for rank, hit in enumerate(result.hits, 1):
            grade = question.relevance.get(hit.document_id, 0)
            table.add_row(
                name.upper() if rank == 1 else "",
                str(rank),
                Text(hit.document_id, style="bold green" if grade else ""),
                str(hit.chunk_index),
                str(grade),
                f"{hit.score:.4f}",
                f"{hit.bm25_rank or '—'}/{hit.vector_rank or '—'}/{hit.hybrid_rank}"
                if hit.hybrid_rank
                else "—",
            )
        table.add_section()
    console.print(table)
    for name, result in matches.items():
        if result.latency_ms is not None:
            stages = ", ".join(f"{key} {ms:.2f}" for key, ms in result.stage_ms.items())
            breakdown = f" ({stages})" if len(result.stage_ms) > 1 else ""
            console.print(f"{name.upper()} {result.latency_ms:.2f} ms{breakdown}")
