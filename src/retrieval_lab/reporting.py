"""Terminal views for benchmark summaries and individual query rankings."""

from rich import box
from rich.console import Console
from rich.table import Column, Table
from rich.text import Text

from retrieval_lab.models import Comparison, QueryResult, Report, RunInfo, RunSummary, Strategy
from retrieval_lab.regression import CheckResult
from retrieval_lab.statistics import Difference


def show_reports(reports: list[Report], run: RunInfo | None) -> None:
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
    if run:
        console.print(
            f"{run.name} · {run.id} · {first.config.chunking} · "
            f"{first.config.chunk_size} words · {first.config.overlap} overlap",
            style="bold",
        )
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
    for report in reports:
        if report.confidence_95:
            intervals = "  ".join(
                f"{key} [{ci.low:.3f}, {ci.high:.3f}]" for key, ci in report.confidence_95.items()
            )
            console.print(f"{report.strategy.upper()} 95% CI · {intervals}")
    if run:
        memory = (
            f"{run.process_peak_rss_mib:.1f} MiB process peak · "
            if run.process_peak_rss_mib is not None
            else ""
        )
        console.print(
            f"{run.elapsed_s:.3f}s elapsed · {run.cpu_s:.3f}s CPU · "
            f"{memory}{run.embedding_tokens:,} embedding tokens"
        )
        if run.compute_usd is not None:
            console.print(f"Estimated compute · ${run.compute_usd:.6f}")
        if run.embedding_usd is not None:
            console.print(f"Estimated embeddings · ${run.embedding_usd:.6f}")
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
        for doc_id, stages in (result.relevant_stages or {}).items():
            trace = " → ".join(
                f"{stage} {rank.rank or rank.status}" for stage, rank in stages.items()
            )
            console.print(f"{name.upper()} · {doc_id} · {trace}")
        if result.latency_ms is not None:
            stages = ", ".join(f"{key} {ms:.2f}" for key, ms in result.stage_ms.items())
            breakdown = f" ({stages})" if len(result.stage_ms) > 1 else ""
            console.print(f"{name.upper()} {result.latency_ms:.2f} ms{breakdown}")


def show_history(runs: list[RunInfo | RunSummary]) -> None:
    table = Table(
        Column("Run ID", no_wrap=True),
        Column("Name", overflow="fold"),
        "UTC",
        "Search",
        "Chunking",
        "K",
        pad_edge=False,
    )
    for run in runs:
        cfg = run.config
        table.add_row(
            run.id,
            run.name,
            run.created_at.strftime("%m-%d %H:%M"),
            ", ".join(run.strategies),
            f"{cfg.chunking} {cfg.chunk_size}/{cfg.overlap}",
            str(cfg.top_k),
        )
    Console(markup=False, highlight=False).print(table)


def show_differences(
    differences: list[Difference],
    left: str | None,
    right: str | None,
) -> None:
    console = Console(markup=False, highlight=False)
    if left and right:
        console.print(f"{left} → {right}")
    table = Table("Strategy", "Metric", "Change", "Paired 95% CI")
    for diff in differences:
        label = (
            diff.candidate
            if diff.baseline == diff.candidate
            else f"{diff.baseline} → {diff.candidate}"
        )
        for key, ci in diff.confidence_95.items():
            table.add_row(
                label,
                f"{key}@{diff.top_k}",
                f"{getattr(diff.delta, key):+.4f}",
                f"[{ci.low:+.4f}, {ci.high:+.4f}]",
            )
        if diff.p95_delta_ms is not None:
            table.add_row(label, "P95 latency", f"{diff.p95_delta_ms:+.2f} ms", "—")
        if diff.index_delta_ms is not None:
            table.add_row(label, "Index time", f"{diff.index_delta_ms:+.2f} ms", "—")
        table.add_section()
    console.print(table)
    for warning in dict.fromkeys(w for d in differences for w in d.warnings):
        console.print(f"Warning · {warning}")
    first = differences[0]
    console.print(f"Chunk count change · {first.chunk_delta:+d}")
    for key, change in first.run_deltas.items():
        console.print(f"Run {key.replace('_', ' ')} · {change:+.6g}")


def show_sweep(results: list[Report | Comparison]) -> None:
    console = Console(markup=False, highlight=False)
    table = Table(
        Column("Run", overflow="fold"), "Strategy", "K", "Recall", "MRR", "NDCG", "P95 ms"
    )
    for result in results:
        reports = result.reports if isinstance(result, Comparison) else [result]
        for report in reports:
            table.add_row(
                result.run.name if result.run else "—",
                report.strategy,
                str(report.config.top_k),
                f"{report.metrics.recall:.4f}",
                f"{report.metrics.mrr:.4f}",
                f"{report.metrics.ndcg:.4f}",
                f"{report.performance.p95_ms:.2f}" if report.performance else "—",
            )
        table.add_section()
    console.print(table)
    console.print("Use report --run NAME for details or compare BASELINE CANDIDATE for changes.")


CHECK_COLUMNS = (
    "Strategy",
    "Metric",
    "Baseline",
    "Candidate",
    "Change",
    "95% CI",
    "Limit",
    "Status",
)


def check_rows(result: CheckResult) -> list[list[str]]:
    rows: list[list[str]] = []
    limits = result.thresholds.quality_limits()
    for check in result.checks:
        if check.metric == "p95_ms":
            label = "P95 ms"
            pct = check.increase_pct
            change = f"{pct:+.2f}%" if pct is not None else "—"
            budget = result.thresholds.max_p95_increase_pct
            ceiling = result.thresholds.max_p95_ms
            budgets = [f"+{budget:g}%"] if budget is not None else []
            if ceiling is not None:
                budgets.append(f"{ceiling:g} ms")
            limit = " and ".join(budgets) or "—"
        else:
            name = "Recall" if check.metric == "recall" else check.metric.upper()
            label = f"{name}@{result.top_k}"
            change = f"{check.delta:+.4f}"
            limit = f"{-limits[check.metric]:g}"
        ci = check.confidence_95
        rows.append(
            [
                check.strategy.upper(),
                label,
                f"{check.baseline:.4f}" if check.baseline is not None else "—",
                f"{check.candidate:.4f}" if check.candidate is not None else "—",
                change,
                f"[{ci.low:+.4f}, {ci.high:+.4f}]" if ci else "—",
                limit,
                check.status.upper(),
            ]
        )
    return rows


def check_title(result: CheckResult) -> str:
    title = "Retrieval check · " + ("PASS" if result.passed else "FAIL")
    uncertain = sum(check.status == "uncertain" for check in result.checks)
    return f"{title} ({uncertain} uncertain)" if uncertain else title


def check_note(result: CheckResult) -> str:
    noun = "query" if result.queries == 1 else "queries"
    note = f"{result.queries} {noun} · Paired 95% intervals for quality changes."
    if result.thresholds.require_confidence:
        note += " A quality drop fails only when the entire interval exceeds the allowed drop."
    if result.thresholds.max_p95_increase_pct is None and result.thresholds.max_p95_ms is None:
        note += " P95 latency is advisory."
    return note


def show_check(result: CheckResult) -> None:
    table = Table(
        "Search",
        "Metric",
        "Before",
        "After",
        "Change",
        "95% CI",
        "Limit",
        "Status",
        title=check_title(result),
        box=box.SIMPLE_HEAD,
        padding=(0, 0),
        pad_edge=False,
    )
    for cells in check_rows(result):
        table.add_row(*cells, style="bold red" if cells[-1] == "FAIL" else None)
    console = Console(markup=False, highlight=False)
    console.print(table)
    console.print(check_note(result))


def check_markdown(result: CheckResult) -> str:
    lines = [
        "## " + check_title(result),
        "",
        check_note(result),
        "",
        "| " + " | ".join(CHECK_COLUMNS) + " |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in check_rows(result))
    return "\n".join(lines) + "\n"
