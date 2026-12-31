"""Generate portable benchmark artifacts without a running database or web server."""

import csv
import html
import json
import re
from collections.abc import Iterator, Sequence
from importlib.resources import files
from io import StringIO
from string import Template
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from retrieval_lab import reporting
from retrieval_lab.models import Comparison, Report, RunInfo
from retrieval_lab.regression import CheckResult

type Result = Annotated[Report | Comparison, Field(discriminator="schema_version")]
ExportFormat = Literal["html", "csv", "markdown", "json"]


def _rows(
    results: Sequence[Result], refs: Sequence[str | None] | None
) -> Iterator[tuple[str, RunInfo | None, Report]]:
    labels = refs if refs is not None else [None] * len(results)
    for result, label in zip(results, labels, strict=True):
        # Only a validated reference may start with @ in a spreadsheet.
        ref = label if label and re.fullmatch(r"@[a-f0-9]{8,32}(?:#[1-9][0-9]*)?", label) else ""
        for report in result.reports if isinstance(result, Comparison) else [result]:
            yield ref, result.run, report


def _csv_text(value: str) -> str:
    # Spreadsheet applications can interpret untrusted run labels as formulas.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def _csv(results: Sequence[Result], refs: Sequence[str | None] | None) -> str:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "ref",
            "run_id",
            "run_name",
            "dataset",
            "strategy",
            "top_k",
            "queries",
            "documents",
            "chunks",
            "chunking",
            "chunk_size",
            "overlap",
            "bm25_k1",
            "bm25_b",
            "candidate_count",
            "rrf_k",
            "rerank_count",
            "recall",
            "mrr",
            "ndcg",
            "p50_ms",
            "p95_ms",
            "index_ms",
            "run_embedding_tokens",
            "run_compute_usd",
            "run_embedding_usd",
            "corpus_sha256",
            "dataset_sha256",
            "git_commit",
            "git_dirty",
            "code_sha256",
        ]
    )
    for ref, run, report in _rows(results, refs):
        timing, scores, cfg = report.performance, report.metrics, report.config
        writer.writerow(
            [
                ref,
                _csv_text(run.id) if run else "",
                _csv_text(run.name) if run else "",
                _csv_text(run.dataset or "") if run else "",
                report.strategy,
                cfg.top_k,
                len(report.queries),
                report.document_count,
                report.chunk_count,
                cfg.chunking,
                cfg.chunk_size,
                cfg.overlap,
                cfg.bm25_k1,
                cfg.bm25_b,
                cfg.candidate_count,
                cfg.rrf_k,
                cfg.rerank_count,
                scores.recall,
                scores.mrr,
                scores.ndcg,
                timing.p50_ms,
                timing.p95_ms,
                timing.index_ms,
                run.embedding_tokens if run else None,
                run.compute_usd if run else None,
                run.embedding_usd if run else None,
                _csv_text(report.corpus_sha256),
                _csv_text(report.dataset_sha256),
                _csv_text(run.environment.git_commit or "") if run else "",
                run.environment.git_dirty if run else None,
                run.environment.code_sha256 if run else "",
            ]
        )
    return buffer.getvalue()


def _escape(value: str) -> str:
    text = html.escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\`*_{}\[\]()|~])", r"\\\1", text)


def _markdown(results: Sequence[Result], title: str) -> str:
    lines = [f"# {_escape(title)}", ""]
    for result in results:
        reports = result.reports if isinstance(result, Comparison) else [result]
        first, run = reports[0], result.run
        if run:
            lines.extend([f"## {_escape(run.name)} · {_escape(run.id)}", ""])
        cfg = first.config
        lines.extend(
            [
                f"{first.document_count:,} documents · {first.chunk_count:,} chunks · "
                f"{len(first.queries):,} queries · {cfg.chunking} · {cfg.chunk_size} words · "
                f"{cfg.overlap} overlap",
                "",
                f"| Strategy | Recall@{cfg.top_k} | MRR@{cfg.top_k} | NDCG@{cfg.top_k} "
                "| P50 (ms) | P95 (ms) | Index (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in reports:
            t, m = r.performance, r.metrics
            times = f"{t.p50_ms:.2f} | {t.p95_ms:.2f} | {t.index_ms:.2f}" if t else "— | — | —"
            lines.append(
                f"| {r.strategy} | {m.recall:.4f} | {m.mrr:.4f} | {m.ndcg:.4f} | {times} |"
            )
        lines.append("")
        for r in reports:
            if r.confidence_95:
                intervals = ", ".join(
                    f"{_escape(key)} [{ci.low:.4f}, {ci.high:.4f}]"
                    for key, ci in r.confidence_95.items()
                )
                lines.extend([f"**{r.strategy} 95% CI** · {intervals}", ""])
    return "\n".join(lines)


def _json(results: list[Result], *, indent: int | None = None) -> str:
    if len(results) == 1:
        return results[0].model_dump_json(indent=indent, exclude_none=True)
    return TypeAdapter(list[Result]).dump_json(results, indent=indent, exclude_none=True).decode()


def check_html(
    baseline: Result,
    candidate: Result,
    check: CheckResult,
    *,
    refs: Sequence[str | None] | None = None,
) -> str:
    return _html([baseline, candidate], reporting.check_title(check), check, refs=refs)


def _html(
    results: list[Result],
    title: str,
    check: CheckResult | None = None,
    *,
    refs: Sequence[str | None] | None = None,
) -> str:
    assets = files("retrieval_lab").joinpath("templates")
    page = Template(assets.joinpath("report.html").read_text(encoding="utf-8"))
    verdict = None
    if check:
        verdict = {
            "headers": reporting.CHECK_COLUMNS,
            "rows": reporting.check_rows(check),
            "note": reporting.check_note(check),
        }
    # HTML parses script end tags even inside application/json data blocks.
    payload = json.dumps(
        {
            # Preserve integer precision and document order on download from JavaScript.
            "json": _json(results),
            "csv": _csv(results, refs),
            "markdown": reporting.check_markdown(check) if check else _markdown(results, title),
            "check": verdict,
        },
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    return page.substitute(
        title=html.escape(title),
        payload=payload,
        style=assets.joinpath("report.css").read_text(encoding="utf-8"),
        script=assets.joinpath("report.js").read_text(encoding="utf-8"),
    )


def export(
    results: Result | Sequence[Result],
    format: ExportFormat = "html",
    *,
    title: str | None = None,
    refs: Sequence[str | None] | None = None,
) -> str:
    """Render an offline HTML report, a CSV or Markdown summary, or full JSON.

    Supply one public artifact reference per result for CSV and HTML downloads.
    HTML and JSON include the query text, relevance labels and ranked document IDs.
    Only share these files with people who can access the underlying evaluation data.
    """
    items = [results] if isinstance(results, Report | Comparison) else list(results)
    if not items:
        raise ValueError("No benchmark results to export")
    run = items[0].run
    title = title or (run.dataset if run else None) or "Retrieval benchmark"
    if format == "html":
        return _html(items, title, refs=refs)
    if format == "csv":
        return _csv(items, refs)
    if format == "markdown":
        return _markdown(items, title)
    if format == "json":
        return _json(items, indent=2)
    raise ValueError(f"Unsupported export format: {format}")
