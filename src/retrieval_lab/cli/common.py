"""Resolve saved runs and common CLI options."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from retrieval_lab import artifact_store, storage
from retrieval_lab.artifacts import load_with_ref
from retrieval_lab.exports import Result


class OutputFormat(StrEnum):
    terminal = "terminal"
    json = "json"


FormatOption = Annotated[OutputFormat, typer.Option("--format", help="Report output format.")]


RunOption = Annotated[
    str | None,
    typer.Option("--run", help="Run ID, latest run with that name, JSON file, or sweep.json#NAME."),
]


def load_runs(run: str | None, experiment: Path | None = None) -> tuple[str | None, list[Result]]:
    if run:
        path, sep, selector = run.partition("#")
        if path.startswith("@"):
            selected = artifact_store.resolve(run, experiment)
            return selected.ref, selected.runs(require_queries=True)
        if Path(path).is_file():
            ref, results = load_with_ref(Path(path))
            if not sep:
                return ref or path, results
            n = artifact_store.select_number(results, selector)
            return f"{ref or path}#{n}", [results[n - 1]]
    with storage.workspace() as connection:
        saved = storage.load_report(connection, run)
    if saved is None:
        if run:
            raise ValueError(f"Unknown run: {run}")
        raise ValueError("No report. Run 'retrieval-lab run DATASET' first.")
    return run, [saved]


def single_run(run: str | None, experiment: Path | None = None) -> tuple[str | None, Result]:
    ref, results = load_runs(run, experiment)
    if len(results) != 1:
        raise ValueError(f"Select {run}#1 through {run}#{len(results)} or use #NAME")
    return ref, results[0]
