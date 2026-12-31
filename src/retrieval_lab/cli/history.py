"""Browse history, verify results and trace related executions."""

from pathlib import Path
from typing import Annotated

import typer

from retrieval_lab import artifact_store, reporting, sdk, storage
from retrieval_lab.cli.common import FormatOption, OutputFormat
from retrieval_lab.command import emit
from retrieval_lab.iteration import diff_procedures
from retrieval_lab.observations import ExecutionSummary, scoped_summary, summary
from retrieval_lab.pagination import AllRows, Count, Limit, Offset, Page, page_size, paginate


def history(
    limit: Limit = None,
    offset: Offset = 0,
    all_rows: AllRows = False,
    count: Count = False,
    experiment: Path | None = None,
    procedure: str = "",
    json: bool = False,
    workspace: Annotated[
        bool,
        typer.Option(
            "--workspace", help="Read legacy PostgreSQL runs instead of offline artifacts."
        ),
    ] = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """List offline artifact references. Use --workspace for legacy PostgreSQL history."""
    if not workspace:
        items = [
            dict(
                summary(path, a),
                created_at=a.metadata.created_at.isoformat() if a.metadata.created_at else "",
            )
            for path, a in artifact_store.history(experiment)
            if a.procedure_id.startswith(procedure)
        ]
        if not count:
            items.sort(key=lambda item: str(item["created_at"]), reverse=True)
        page = paginate(items, limit, offset, all_rows, count, default=20)
        if json or output_format == OutputFormat.json:
            emit(page.payload(), True)
        else:
            typer.echo(page.caption())
            for item in page.items:
                typer.echo(f"{item['ref']}  {str(item['created_at'])[:19]:19}  {item['artifact']}")
        return
    if experiment or procedure:
        raise typer.BadParameter(
            "Workspace history cannot be filtered by artifact directory or procedure"
        )
    with storage.workspace() as connection:
        total = storage.history_count(connection)
        size = page_size(total, limit, offset, all_rows, count, default=20)
        runs = storage.history(connection, size, offset)
    workspace_page = Page(runs, total, offset, size)
    if json or output_format == OutputFormat.json:
        emit(
            workspace_page.payload()
            | {
                "items": [
                    r.model_dump(mode="json", exclude_none=True) for r in workspace_page.items
                ]
            },
            True,
        )
    else:
        typer.echo(workspace_page.caption())
        reporting.show_history(workspace_page.items)


def verify(
    original: str,
    replay: str,
    experiment: Path | None = None,
    score_tolerance: Annotated[
        float, typer.Option(min=0, help="Maximum absolute hit score drift.")
    ] = 1e-6,
    metrics_only: Annotated[
        bool,
        typer.Option(
            "--metrics-only",
            help="Require input, setting and metric agreement. Allow ranking drift.",
        ),
    ] = False,
    limit: Annotated[int, typer.Option(min=1, help="Maximum changed query examples.")] = 10,
    json: bool = False,
) -> None:
    """Verify replay inputs, quality, rankings and scores offline. Timings are advisory."""
    result = sdk.verify(
        artifact_store.resolve(original, experiment),
        artifact_store.resolve(replay, experiment),
        limit=limit,
        metrics_only=metrics_only,
        score_tolerance=score_tolerance,
    )
    emit(result.model_dump(), json)
    if not result.passed:
        raise typer.Exit(1)


def diff(baseline: str, candidate: str, experiment: Path | None = None, json: bool = False) -> None:
    """Show only the procedure fields that changed."""
    before = artifact_store.resolve(baseline, experiment).procedure
    after = artifact_store.resolve(candidate, experiment).procedure
    emit(diff_procedures(before, after), json)


def lineage(reference: str, experiment: Path | None = None, json: bool = False) -> None:
    """Walk a run's ancestry back to its original procedure."""
    selection = artifact_store.resolve(reference, experiment)
    seen: set[str] = set()
    ancestry: list[ExecutionSummary] = []
    while True:
        item = selection.artifact
        if item.id in seen:
            raise ValueError("Cycle in artifact lineage")
        seen.add(item.id)
        ancestry.append(scoped_summary(selection))
        if not item.parent_id:
            break
        ref = "@" + item.parent_id
        if isinstance(item, sdk.Artifact) and item.parent_configuration:
            ref += f"#{item.parent_configuration}"
        selection = artifact_store.resolve(ref, selection.path.parent.parent)
    emit(ancestry[::-1], json)


def summarize(
    references: Annotated[
        list[str] | None, typer.Argument(help="Specific trials or sweep rows.")
    ] = None,
    procedure: Annotated[str | None, typer.Option(help="Whole procedure ID or prefix.")] = None,
    configuration: Annotated[
        str | None, typer.Option(help="Configuration ID or prefix from snapshot --json.")
    ] = None,
    experiment: Path | None = None,
    json: bool = False,
) -> None:
    """Summarize compatible trials using the median and range of per-trial P95s.

    Use --configuration to group a sweep row with its standalone replays.
    To select compatible trials across a longer history, use summarize @ID#1 @REPLAY.
    """
    if sum(map(bool, (references, procedure, configuration))) != 1:
        raise typer.BadParameter("Choose explicit references, --procedure ID or --configuration ID")
    if references:
        selected = [artifact_store.resolve(ref, experiment) for ref in references]
        emit(sdk.summarize_configuration(selected), json)
        return
    if configuration:
        matches = [
            s
            for path, artifact in artifact_store.entries(experiment)
            if isinstance(artifact, sdk.Artifact)
            for s in artifact_store.Selection(path, artifact).configurations()
            if s.configuration_id.startswith(configuration)
        ]
        emit(sdk.summarize_configuration(matches), json)
        return
    trials = [
        a
        for _, a in artifact_store.entries(experiment)
        if procedure and a.procedure_id.startswith(procedure)
    ]
    if any(isinstance(a, sdk.IndexArtifact) for a in trials):
        raise ValueError("Trial summary requires retrieval measurements")
    emit(sdk.summarize([a for a in trials if isinstance(a, sdk.Artifact)]), json)
