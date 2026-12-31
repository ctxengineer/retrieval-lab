"""Inspect artifact metadata, documents and individual queries."""

from pathlib import Path
from typing import Annotated, Literal

import typer

from retrieval_lab import artifact_store, inspection, reporting
from retrieval_lab.cli.common import FormatOption, OutputFormat, RunOption, single_run
from retrieval_lab.command import emit
from retrieval_lab.models import Comparison, QueryResult, Strategy
from retrieval_lab.observations import observe, show_snapshot, snapshot
from retrieval_lab.pagination import AllRows, Count, Limit, Offset, paginate


def snapshot_command(reference: str, experiment: Path | None = None, json: bool = False) -> None:
    """Show configuration references, sweep parameters and headline metrics."""
    selected = artifact_store.resolve(reference, experiment)
    if json:
        emit(snapshot(selected), True)
    else:
        show_snapshot(selected)


View = Literal[
    "document",
    "manifest",
    "summary",
    "metrics",
    "procedure",
    "environment",
    "timings",
    "result",
    "artifact",
]


def get(
    view: Annotated[View, typer.Argument()],
    reference: Annotated[str, typer.Argument()],
    document_id: Annotated[str | None, typer.Argument(help="Document ID for get document.")] = None,
    documents: Annotated[
        Path | None, typer.Option(help="Verify and read this original corpus.")
    ] = None,
    experiment: Path | None = None,
    json: bool = False,
) -> None:
    """Read an artifact offline. Use metrics for scores, intervals and hit counts.

    See timings for stages, manifest for input hashes, and document @ID DOC_ID for
    verified original text. Use summary for measurements and fingerprints together.
    """
    selected = artifact_store.resolve(reference, experiment)
    if view == "document":
        if document_id is None:
            raise typer.BadParameter("Use get document @ID DOCUMENT_ID")
        doc = inspection.lookup(selected, documents).get(document_id)
        if doc is None:
            raise ValueError(f"Unknown document ID {document_id!r}")
        emit(doc.model_dump(exclude={"section_starts"}), json)
        return
    if document_id is not None or documents:
        raise typer.BadParameter("Use document IDs and --documents with get document")
    emit(observe(view, selected), json)


def inspect_query(
    reference: Annotated[str | None, typer.Argument()] = None,
    query: Annotated[str | None, typer.Option(help="Question ID in the dataset.")] = None,
    run: RunOption = None,
    strategy: Strategy | None = None,
    snippets: Annotated[
        bool, typer.Option("--snippets", help="Show local hit and target text with --query.")
    ] = False,
    documents: Annotated[Path | None, typer.Option(help="Original corpus for --snippets.")] = None,
    misses: bool = False,
    slowest: Annotated[int | None, typer.Option(min=1)] = None,
    limit: Limit = None,
    offset: Offset = 0,
    all_rows: AllRows = False,
    count: Count = False,
    experiment: Path | None = None,
    json: bool = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Inspect a query, including relevant-document stage ranks for new runs.

    Use --query ID --snippets for local text. Export per-query measurements with
    --all --json and join .items[].query to the external question ID.
    """
    if reference and run:
        raise typer.BadParameter("Choose a reference or --run")
    if slowest and limit:
        raise typer.BadParameter("Use --slowest N or --limit N")
    if query and (misses or slowest or limit or offset or all_rows or count):
        raise typer.BadParameter("Use --query alone or filter a list of queries")
    if documents and not snippets:
        raise typer.BadParameter("Use --documents with --snippets")
    if snippets and (not query or not (reference or run)):
        raise typer.BadParameter("Use inspect @ID --query QUERY --snippets")
    _, saved = single_run(reference or run, experiment)
    rows = saved.reports if isinstance(saved, Comparison) else [saved]
    rows = [row for row in rows if not strategy or row.strategy == strategy]
    if not rows:
        raise ValueError(f"No measurements for {strategy}")
    machine = json or output_format == OutputFormat.json
    if query is None:
        pairs = [
            (row.strategy, q)
            for row in rows
            for q in row.queries
            if (not misses or q.metrics.recall == 0) and (not slowest or q.latency_ms is not None)
        ]
        if slowest:
            pairs.sort(key=lambda pair: pair[1].latency_ms or 0, reverse=True)
        page = paginate(pairs, slowest or limit, offset, all_rows, count)
        emit(
            page.payload()
            | {
                "items": [
                    {
                        "query": q.question.id,
                        "strategy": name,
                        "metrics": q.metrics.model_dump(),
                        "relevant_ranks": {
                            h.document_id: i
                            for i, h in enumerate(q.hits, 1)
                            if q.question.relevance.get(h.document_id, 0) > 0
                        },
                        "tags": q.question.tags,
                        "latency_ms": q.latency_ms,
                    }
                    for name, q in page.items
                ]
            },
            machine,
        )
        return
    matches: dict[Strategy, QueryResult] = {
        row.strategy: q for row in rows for q in row.queries if q.question.id == query
    }
    if not matches:
        raise ValueError(f"Unknown query ID: {query}")
    excerpts: dict[Strategy, dict[str, str]] = {}
    if snippets:
        docs = inspection.lookup(
            artifact_store.resolve(reference or run or "", experiment), documents
        )
        excerpts = {key: inspection.snippets(q, rows[0].config, docs) for key, q in matches.items()}
    if machine:
        data = {key: q.model_dump(mode="json", exclude_none=True) for key, q in matches.items()}
        for key, text in excerpts.items():
            data[key]["snippets"] = text
        emit(data, True)
        return
    reporting.show_query(matches)
    for key, text in excerpts.items():
        for doc_id, excerpt in text.items():
            typer.echo(f"{key} · {doc_id} · {excerpt}")
