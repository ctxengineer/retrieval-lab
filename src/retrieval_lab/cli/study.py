"""Run the study protocol and compare measurements against published scores."""

import csv
import json
import os
import subprocess
from math import isfinite
from pathlib import Path

import typer

from retrieval_lab import artifact_store, diagnostics, evidence, sdk
from retrieval_lab.artifacts import reports
from retrieval_lab.cli.reports import check_output
from retrieval_lab.models import Report
from retrieval_lab.regression import DEFAULT_THRESHOLDS
from retrieval_lab.study import (
    FUSION,
    ROOT,
    SWEEPS,
    TESTS,
    THREADS,
    TITLES,
    TRIALS,
    StudyAnalysis,
    archive,
    definition,
    label,
    load_round,
    read_trial,
)
from retrieval_lab.study_reports import demo as render_demo
from retrieval_lab.study_reports import write_analysis

app = typer.Typer(no_args_is_help=True)


@app.command()
def run(directory: Path, resume: bool = False, include_depths: bool = False) -> None:
    """Run training sweeps once and repeat each complete test collection three times."""
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(name, 1) for name in SWEEPS]
    jobs.extend((name, trial) for trial in range(1, TRIALS + 1) for name in TESTS)
    jobs.extend((name, trial) for trial in range(1, TRIALS + 1) for name in FUSION.values())
    if include_depths:
        jobs.extend([("scifact-depth", 1), ("nfcorpus-depth", 1)])
    if not resume and any(archive(directory, *job).exists() for job in jobs):
        raise typer.BadParameter("Study results already exist. Use --resume or a fresh directory.")
    for name, trial in jobs:
        target = archive(directory, name, trial)
        if resume and target.exists():
            read_trial(target, name)
            continue
        typer.echo(f"Running {name} (trial {trial})")
        # A fresh process keeps model loading and peak memory comparable across trials.
        completed = subprocess.run(
            ["retrieval-lab", "run", "--procedure", "-", "--experiment", str(directory), "--json"],
            input=definition(name).model_dump_json(),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
            env=os.environ | THREADS,
        )
        source = Path(json.loads(completed.stdout)["artifact"])
        read_trial(source, name)
        os.link(source, target)


@app.command()
def quality(study: str, directory: Path, replay: bool = False) -> None:
    """Gate a full test split against frozen aggregate scores. Replay reads trial one."""
    if study not in TESTS:
        raise typer.BadParameter(f"Choose one of {TESTS}")
    directory.mkdir(parents=True, exist_ok=True)
    if not replay:
        names = (study, FUSION[study])
        if any(archive(directory, name).exists() for name in names):
            raise typer.BadParameter("Use a fresh directory or --replay")
        for name in names:
            path = archive(directory, name)
            artifact = sdk.execute(definition(name), directory)
            os.link(directory / "results" / f"{artifact.id}.json", path)

    reference = ROOT / "results"
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    inputs = next(row for row in manifest["inputs"] if row["file"] == archive(ROOT, study).name)
    with (reference / "scores.csv").open(encoding="utf-8") as stream:
        baseline = {r["setting"]: r for r in csv.DictReader(stream) if r["study"] == study}

    # This gate checks quality only. Its timing measurements are advisory.
    loaded = load_round(directory, study, 1, controlled=False)
    rows = [r for result in loaded for r in reports(result)]
    if len(rows) != len(baseline) or {label(study, r) for r in rows} != baseline.keys():
        raise ValueError("Candidate settings differ from the reference study")

    typer.echo(f"## {TITLES[study]} quality vs. published scores")
    typer.echo("Each cell shows the candidate score and absolute change. P95 is advisory.\n")
    typer.echo("| Setting | Queries | Recall@5 | MRR@5 | NDCG@5 | P95 ms | Gate |")
    typer.echo("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    failed = False
    for report in rows:
        setting = label(study, report)
        ref = baseline[setting]
        if (
            report.dataset_sha256 != inputs["dataset_sha256"]
            or report.corpus_sha256 != inputs["corpus_sha256"]
            or len({q.question.id for q in report.queries}) != len(report.queries)
            or len(report.queries) != int(ref["queries"])
            or report.config.top_k != int(ref["top_k"])
        ):
            raise ValueError(f"Unmatched inputs or missing measurements for {setting}")
        verdict = "PASS"
        cells = [setting, ref["queries"]]
        for metric, limit in DEFAULT_THRESHOLDS.quality_limits().items():
            value = float(getattr(report.metrics, metric))
            delta = value - float(ref[metric])
            if not isfinite(delta) or not 0 <= value <= 1 or delta < -limit - 1e-12:
                verdict = "FAIL"
                failed = True
            cells.append(f"{value:.4f} ({delta:+.4f})")
        cells.extend([f"{report.performance.p95_ms:.1f}", verdict])
        typer.echo("| " + " | ".join(cells) + " |")
    if failed:
        raise typer.Exit(1)


@app.command()
def analyze(directory: Path) -> None:
    """Summarize completed trials without connecting to PostgreSQL."""
    analysis = StudyAnalysis()
    for study in (*TESTS, *SWEEPS):
        count = TRIALS if study in TESTS else 1
        rounds: list[list[Report]] = []
        for trial in range(1, count + 1):
            loaded = load_round(directory, study, trial, analysis.provenance)
            rounds.append(analysis.record(study, trial, loaded))
            if trial == 1:
                title = TITLES[study] + (" · Trial 1" if study in TESTS else " · SciFact training")
                artifact_store.write_export(
                    directory / f"{study}.html", sdk.export(loaded, title=title)
                )
        analysis.summarize(study, rounds)
    write_analysis(directory, analysis)
    typer.echo(f"Saved {directory / 'index.html'} and {directory / 'results'}")


@app.command()
def demo(output: Path) -> None:
    """Build the offline HTML demo from the published study and support example."""
    check_output("html", output)
    render_demo(output)


app.command("diagnose")(diagnostics.diagnose)
app.command("evidence")(evidence.evaluate)
