"""Write CSV, provenance and standalone HTML for the retrieval study."""

import csv
import json
from collections.abc import Mapping
from importlib.resources import files
from io import StringIO
from pathlib import Path

from retrieval_lab import sdk
from retrieval_lab.artifact_store import write_export
from retrieval_lab.study import EXPERIMENTS, ROOT, THREADS, Row, StudyAnalysis


def write_csv(path: Path, rows: list[Row]) -> None:
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_export(path, buffer.getvalue())


def write_analysis(directory: Path, analysis: StudyAnalysis) -> None:
    output = directory / "results"
    output.mkdir(exist_ok=True)
    if analysis.environment is None:
        raise ValueError("Missing study environment")
    write_csv(output / "scores.csv", analysis.scores)
    write_csv(output / "paired.csv", analysis.differences)
    write_csv(output / "timings.csv", analysis.times)
    manifest = {
        "threads": THREADS,
        "environment": analysis.environment.model_dump(exclude={"git_dirty"}),
        "models": analysis.models,
        "inputs": analysis.provenance,
    }
    write_export(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    render(
        directory / "index.html",
        {
            "scores": analysis.scores,
            "paired": analysis.differences,
            "examples": analysis.cases,
            **diagnostics(output),
        },
    )


type _OverviewValue = list[Row] | dict[str, list[Row]] | list[dict[str, str]] | dict[str, str] | str


def render(path: Path, data: Mapping[str, _OverviewValue]) -> None:
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (
        files("retrieval_lab").joinpath("templates", "overview.html").read_text(encoding="utf-8")
    )
    write_export(path, template.replace("{{STUDY}}", payload))


SUPPLEMENTS = ("slices", "cases", "depths", "context")


def diagnostics(directory: Path) -> dict[str, list[dict[str, str]]]:
    return {
        name: list(
            csv.DictReader((directory / f"{name}.csv").read_text(encoding="utf-8").splitlines())
        )
        for name in SUPPLEMENTS
        if (directory / f"{name}.csv").is_file()
    }


def demo(output: Path) -> None:
    """Build the offline demo from published measurements, ranked IDs and the public example."""
    files = {
        name: (ROOT / "results" / name).read_text(encoding="utf-8")
        for name in (
            "scores.csv",
            "paired.csv",
            "timings.csv",
            "manifest.json",
            *(f"{name}.csv" for name in SUPPLEMENTS),
        )
    }

    def rows(name: str) -> list[Row]:
        labels = {"study", "setting", "baseline", "candidate"}
        return [
            {key: value if key in labels else float(value) for key, value in row.items()}
            for row in csv.DictReader(files[name].splitlines())
        ]

    example = sdk.load_artifact(EXPERIMENTS / "technical-support/results/baseline.json")
    if not isinstance(example, sdk.Artifact) or len(example.result.runs) != 1:
        raise ValueError("Expected one technical support configuration")
    render(
        output,
        {
            "scores": rows("scores.csv"),
            "paired": rows("paired.csv"),
            "examples": {},
            **diagnostics(ROOT / "results"),
            "downloads": files,
            "example": sdk.export(
                example.result.runs, title="Equipment manuals · Example", refs=[example.ref]
            ),
        },
    )
