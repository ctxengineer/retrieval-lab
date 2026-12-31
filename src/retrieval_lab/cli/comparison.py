"""Compare query results and enforce regression budgets."""

from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import TypeAdapter

from retrieval_lab import artifact_store, inspection, reporting, sdk
from retrieval_lab.cli.common import FormatOption, OutputFormat, single_run
from retrieval_lab.cli.reports import check_output
from retrieval_lab.command import emit
from retrieval_lab.exports import check_html
from retrieval_lab.models import Strategy
from retrieval_lab.observations import query_change
from retrieval_lab.pagination import AllRows, Count, Limit, Offset, paginate
from retrieval_lab.regression import DEFAULT_THRESHOLDS
from retrieval_lab.statistics import compare


def compare_runs(
    baseline: str,
    candidate: Annotated[str | None, typer.Argument()] = None,
    strategies: Annotated[
        str | None, typer.Option(help="Baseline,candidate strategy names in that order.")
    ] = None,
    experiment: Path | None = None,
    json: bool = False,
    baseline_strategy: Annotated[Strategy | None, typer.Option()] = None,
    candidate_strategy: Annotated[Strategy | None, typer.Option()] = None,
    losses: Annotated[
        bool, typer.Option("--losses", help="Queries losing their last relevant hit.")
    ] = False,
    gains: Annotated[
        bool, typer.Option("--gains", help="Queries gaining their first relevant hit.")
    ] = False,
    query: Annotated[
        str | None, typer.Option(help="Show both rankings for one question ID.")
    ] = None,
    snippets: Annotated[
        bool, typer.Option("--snippets", help="Include text with --query.")
    ] = False,
    documents: Annotated[Path | None, typer.Option(help="Original corpus for --snippets.")] = None,
    queries: Annotated[bool, typer.Option("--queries", help="List all paired queries.")] = False,
    improved: Annotated[bool, typer.Option("--improved", help="Queries with higher NDCG.")] = False,
    regressed: Annotated[
        bool, typer.Option("--regressed", help="Queries with lower NDCG.")
    ] = False,
    largest_gains: Annotated[
        int | None, typer.Option(min=1, help="Largest positive NDCG changes by query.")
    ] = None,
    largest_drops: Annotated[
        int | None, typer.Option(min=1, help="Largest negative NDCG changes by query.")
    ] = None,
    limit: Limit = None,
    offset: Offset = 0,
    all_rows: AllRows = False,
    count: Count = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Show candidate minus baseline, with paired 95% bootstrap intervals.

    Compare strategies within one run with compare @ID --strategies bm25,vector.
    Compare configurations with compare @ID#1 @ID#2. Add --queries for paired
    scores or --query ID --snippets for rankings and document excerpts.
    """
    if strategies is not None:
        if baseline_strategy or candidate_strategy:
            raise typer.BadParameter("Use --strategies alone or the two separate strategy flags")
        baseline_strategy, candidate_strategy = TypeAdapter(
            tuple[Strategy, Strategy]
        ).validate_python([s.strip() for s in strategies.split(",")])
    if (snippets and query is None) or (documents and not snippets):
        raise typer.BadParameter("Use --query ID --snippets with an optional --documents path")
    filters = [
        losses,
        gains,
        query is not None,
        improved,
        regressed,
        queries,
        largest_drops is not None,
        largest_gains is not None,
    ]
    largest = largest_drops or largest_gains
    if sum(filters) > 1 or (largest and limit):
        raise typer.BadParameter("Use one query filter and omit --limit with --largest-*")
    left, before = single_run(baseline, experiment)
    right, after = single_run(candidate, experiment) if candidate else (left, before)
    if (left == right or (before.run and after.run and before.run.id == after.run.id)) and (
        not baseline_strategy or not candidate_strategy or baseline_strategy == candidate_strategy
    ):
        raise typer.BadParameter(
            f"Same run on both sides. Compare two different strategies with "
            f"compare {baseline} --strategies bm25,vector or supply another run."
        )
    if any(filters) or count or offset or limit or all_rows:
        changes = sdk.compare_queries(before, after, baseline_strategy, candidate_strategy)
        if losses:
            changes = [
                c for c in changes if c.before.metrics.recall > 0 and c.after.metrics.recall == 0
            ]
        elif gains:
            changes = [
                c for c in changes if c.before.metrics.recall == 0 and c.after.metrics.recall > 0
            ]
        elif query is not None:
            changes = [c for c in changes if c.before.question.id == query]
            if not changes:
                raise ValueError(f"Unknown query ID: {query}")
        elif largest_drops or regressed:
            changes = [c for c in changes if c.delta.ndcg < 0]
        elif largest_gains or improved:
            changes = [c for c in changes if c.delta.ndcg > 0]
        if largest:
            changes.sort(key=lambda c: abs(c.delta.ndcg), reverse=True)
        page = paginate(changes, largest or limit, offset, all_rows, count)
        baseline_source = candidate_source = None
        if snippets:
            baseline_source = inspection.snippet_source(
                artifact_store.resolve(baseline, experiment), documents
            )
            candidate_source = (
                inspection.snippet_source(artifact_store.resolve(candidate, experiment), documents)
                if candidate and candidate != baseline
                else baseline_source
            )
        items = [
            query_change(
                c,
                left,
                right,
                detail=query is not None,
                baseline_source=baseline_source,
                candidate_source=candidate_source,
            )
            for c in page.items
        ]
        emit(page.payload() | {"items": items}, json or output_format == OutputFormat.json)
        return
    differences = compare(before, after, baseline_strategy, candidate_strategy)
    if json or output_format == OutputFormat.json:
        emit(
            [
                d.model_dump(exclude={"baseline_run", "candidate_run"}, exclude_none=True)
                | {
                    "baseline": {"ref": left, "strategy": d.baseline},
                    "candidate": {"ref": right, "strategy": d.candidate},
                }
                for d in differences
            ],
            True,
        )
    else:
        reporting.show_differences(differences, left, right)


DropOption = Annotated[
    float, typer.Option(min=0, max=1, help="Allowed absolute score drop (0.02 = 2 points).")
]


def check(
    before_ref: Annotated[str | None, typer.Argument()] = None,
    after_ref: Annotated[str | None, typer.Argument()] = None,
    baseline: str | None = None,
    candidate: str | None = None,
    experiment: Path | None = None,
    json: bool = False,
    max_recall_drop: DropOption = DEFAULT_THRESHOLDS.max_recall_drop,
    max_mrr_drop: DropOption = DEFAULT_THRESHOLDS.max_mrr_drop,
    max_ndcg_drop: DropOption = DEFAULT_THRESHOLDS.max_ndcg_drop,
    max_p95_increase_pct: Annotated[
        float | None,
        typer.Option(min=0, help="Allowed P95 increase in percent."),
    ] = None,
    max_p95_ms: Annotated[
        float | None,
        typer.Option(min=0, help="Absolute ceiling on candidate P95, in milliseconds."),
    ] = None,
    require_confidence: Annotated[
        bool, typer.Option(help="Fail quality only if the entire paired 95% CI exceeds the budget.")
    ] = False,
    output_format: Annotated[
        Literal["terminal", "json", "markdown"], typer.Option("--format")
    ] = "terminal",
    html: Annotated[
        Path | None, typer.Option(dir_okay=False, help="Write an interactive report.")
    ] = None,
) -> None:
    """Check all strategies against a baseline. Return a nonzero exit code on regression."""
    if (before_ref or after_ref) and (baseline or candidate):
        raise typer.BadParameter("Choose two positional references or --baseline and --candidate")
    baseline, candidate = before_ref or baseline, after_ref or candidate
    if not baseline or not candidate:
        raise typer.BadParameter("Supply a baseline and candidate")
    check_output("html", html, Path(baseline.partition("#")[0]), Path(candidate.partition("#")[0]))
    limits = sdk.Thresholds(
        max_recall_drop=max_recall_drop,
        max_mrr_drop=max_mrr_drop,
        max_ndcg_drop=max_ndcg_drop,
        max_p95_increase_pct=max_p95_increase_pct,
        max_p95_ms=max_p95_ms,
        require_confidence=require_confidence,
    )
    left, before = single_run(baseline, experiment)
    right, after = single_run(candidate, experiment)
    result = sdk.check(before, after, limits)
    if html:
        artifact_store.write_export(html, check_html(before, after, result, refs=[left, right]))
    if json or output_format == "json":
        emit(dict(result.model_dump(mode="json"), baseline_ref=left, candidate_ref=right), True)
    elif output_format == "markdown":
        typer.echo(reporting.check_markdown(result), nl=False)
    else:
        reporting.show_check(result)
    if not result.passed:
        raise typer.Exit(1)
