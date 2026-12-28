"""Run the controlled retrieval study and analyze archived results offline."""

import csv
import hashlib
import json
import os
import subprocess
from math import isfinite
from pathlib import Path
from statistics import median

import typer

from retrieval_lab import sdk
from retrieval_lab.evaluation import fingerprint
from retrieval_lab.experiments import load_experiment
from retrieval_lab.exports import Result
from retrieval_lab.models import Comparison, QueryResult, Report, RunInfo
from retrieval_lab.regression import DEFAULT_THRESHOLDS

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent / "experiments"
# Preserve the study IDs used by published archives and score tables.
CONFIGS = {
    "chunking-sweep": EXPERIMENTS / "chunking/config.yaml",
    "strategy-comparison": EXPERIMENTS / "scifact/config.yaml",
    "nfcorpus": EXPERIMENTS / "nfcorpus/config.yaml",
    "hybrid-tuning": EXPERIMENTS / "hybrid-tuning/config.yaml",
    "reranking-depth": EXPERIMENTS / "reranking-depth/config.yaml",
    "scifact-depth": EXPERIMENTS / "scifact/depth.yaml",
    "scifact-fusion": EXPERIMENTS / "scifact/fusion.yaml",
    "nfcorpus-depth": EXPERIMENTS / "nfcorpus/depth.yaml",
    "nfcorpus-fusion": EXPERIMENTS / "nfcorpus/fusion.yaml",
}
SWEEPS = ("chunking-sweep", "hybrid-tuning", "reranking-depth")
TESTS = ("strategy-comparison", "nfcorpus")
FUSION = {"strategy-comparison": "scifact-fusion", "nfcorpus": "nfcorpus-fusion"}
TRIALS = 3
THREADS = {
    "OMP_NUM_THREADS": "6",
    "MKL_NUM_THREADS": "6",
    "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
app = typer.Typer(no_args_is_help=True)


def archive(directory: Path, study: str, trial: int = 1) -> Path:
    suffix = "" if trial == 1 else f"-{trial}"
    return directory / f"{study}{suffix}.json"


def reports(result: Result) -> list[Report]:
    return result.reports if isinstance(result, Comparison) else [result]


def read_trial(path: Path, study: str) -> list[Result]:
    experiment = load_experiment(CONFIGS[study])
    results = sdk.load(path)
    for result, config in zip(results, experiment.configurations(), strict=True):
        rows = reports(result)
        if (
            result.run is None
            or result.run.dataset != experiment.dataset
            or result.run.query_limit != experiment.query_limit
            or [row.strategy for row in rows] != experiment.strategies
            or any(row.config != config for row in rows)
            or (experiment.query_limit and len(rows[0].queries) != experiment.query_limit)
        ):
            raise ValueError(f"{path} does not match {CONFIGS[study]}")
    return results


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
        temporary = target.with_suffix(".partial")
        subprocess.run(
            [
                "retrieval-lab",
                "benchmark",
                "--config",
                str(CONFIGS[name]),
                "--format",
                "json",
                "--output",
                str(temporary),
            ],
            check=True,
            env=os.environ | THREADS,
        )
        read_trial(temporary, name)
        temporary.replace(target)


type Cell = str | int | float | None
type Row = dict[str, Cell]

TITLES = {
    "strategy-comparison": "SciFact",
    "nfcorpus": "NFCorpus",
    "chunking-sweep": "BM25 chunking",
    "hybrid-tuning": "Hybrid fusion",
    "reranking-depth": "Reranking depth",
}


def label(study: str, report: Report) -> str:
    config = report.config
    if study == "chunking-sweep":
        return f"{config.chunking} {config.chunk_size}"
    if study == "hybrid-tuning":
        return f"{config.candidate_count} per source / k={config.rrf_k}"
    if study == "reranking-depth":
        return f"Top {config.rerank_count}"
    if report.strategy == "hybrid" and config.rrf_k != 60:
        return f"hybrid-k{config.rrf_k}"
    return report.strategy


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
            results = sdk.run(CONFIGS[name])
            path.write_text(sdk.export(results, "json"), encoding="utf-8")

    reference = ROOT / "results"
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    inputs = next(row for row in manifest["inputs"] if row["file"] == archive(ROOT, study).name)
    with (reference / "scores.csv").open(encoding="utf-8") as stream:
        baseline = {r["setting"]: r for r in csv.DictReader(stream) if r["study"] == study}

    loaded = load_round(directory, study, 1, [])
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
            or fingerprint([q.question for q in report.queries]) != report.dataset_sha256
            or len({q.question.id for q in report.queries}) != len(report.queries)
            or len(report.queries) != int(ref["queries"])
            or report.config.top_k != int(ref["top_k"])
            or not report.performance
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


def summarize_trials(study: str, trials: tuple[Report, ...]) -> Row:
    first = trials[0]
    grades = [sum(value > 0 for value in q.question.relevance.values()) for q in first.queries]
    ceiling = sum(min(first.config.top_k, n) / n for n in grades) / len(grades)
    durations: list[float] = []
    medians: list[float] = []
    for report in trials:
        if (
            report.performance is None
            or report.strategy != first.strategy
            or report.config != first.config
            or report.dataset_sha256 != first.dataset_sha256
            or report.corpus_sha256 != first.corpus_sha256
            or report.metrics != first.metrics
            or [q.metrics for q in report.queries] != [q.metrics for q in first.queries]
        ):
            raise ValueError(f"Inconsistent trials for {study} / {first.strategy}")
        durations.append(report.performance.p95_ms)
        medians.append(report.performance.p50_ms)
    return {
        "study": study,
        "setting": label(study, first),
        "queries": len(first.queries),
        "documents": first.document_count,
        "chunks": first.chunk_count,
        "top_k": first.config.top_k,
        "recall": first.metrics.recall,
        "mrr": first.metrics.mrr,
        "ndcg": first.metrics.ndcg,
        "max_recall": ceiling,
        "trials": len(trials),
        "p50_ms": median(medians),
        "p95_ms": median(durations),
        "min_p95_ms": min(durations),
        "max_p95_ms": max(durations),
    }


def paired(study: str, before: Report, after: Report) -> Row:
    (difference,) = sdk.compare(before, after)
    base = {q.question.id: q.metrics.recall for q in before.queries}
    changes = [q.metrics.recall - base[q.question.id] for q in after.queries]
    row: Row = {
        "study": study,
        "baseline": label(study, before),
        "candidate": label(study, after),
        "recall_wins": sum(x > 0 for x in changes),
        "recall_ties": changes.count(0.0),
        "recall_losses": sum(x < 0 for x in changes),
    }
    for metric, interval in difference.confidence_95.items():
        row[metric] = getattr(difference.delta, metric)
        row[f"{metric}_low"] = interval.low
        row[f"{metric}_high"] = interval.high
    return row


def write_csv(path: Path, rows: list[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def contrasts(study: str, rows: list[Report]) -> list[tuple[Report, Report]]:
    if study in TESTS:
        by_strategy = {label(study, r): r for r in rows}
        return [
            (by_strategy[baseline], by_strategy[candidate])
            for baseline, candidate in [
                ("bm25", "vector"),
                ("bm25", "hybrid"),
                ("vector", "hybrid"),
                ("hybrid", "rerank"),
                ("bm25", "rerank"),
                ("hybrid", "hybrid-k10"),
                ("bm25", "hybrid-k10"),
                ("hybrid-k10", "rerank"),
            ]
        ]
    defaults = {
        "chunking-sweep": "fixed 256",
        "hybrid-tuning": "50 per source / k=60",
        "reranking-depth": "Top 30",
    }
    baseline = next(r for r in rows if label(study, r) == defaults[study])
    return [(baseline, r) for r in rows if r is not baseline]


def timing(study: str, trial: int, report: Report, run: RunInfo) -> Row:
    perf = report.performance
    if not perf:
        raise ValueError("Missing latency measurements")
    return {
        "study": study,
        "setting": label(study, report),
        "trial": trial,
        "run_id": run.id,
        "p50_ms": perf.p50_ms,
        "p95_ms": perf.p95_ms,
        "index_ms": perf.index_ms,
        "encoder_load_ms": perf.embeddings.load_ms if perf.embeddings else None,
        "reranker_load_ms": perf.reranker.load_ms if perf.reranker else None,
        "new_embeddings": perf.embeddings.encoded if perf.embeddings else None,
        "cached_embeddings": perf.embeddings.cached if perf.embeddings else None,
        "query_tokens": perf.embeddings.query_tokens if perf.embeddings else None,
        "rerank_p95_ms": perf.stages["rerank"].p95_ms if "rerank" in perf.stages else None,
    }


def relevant_hits(result: QueryResult, report: Report) -> str:
    matches: list[str] = []
    for rank, hit in enumerate(result.hits, 1):
        if not result.question.relevance.get(hit.document_id):
            continue
        detail = f"{hit.document_id} at #{rank}"
        if report.strategy == "rerank" and hit.hybrid_rank:
            detail += f" (from fused #{hit.hybrid_rank})"
        matches.append(detail)
    return ", ".join(matches)


def examples(study: str, before: Report, after: Report) -> list[Row]:
    reference = {q.question.id: q for q in before.queries}
    cases: list[Row] = []
    for candidate in after.queries:
        question = candidate.question
        base = reference[question.id]
        change = candidate.metrics.recall - base.metrics.recall
        if not change:
            continue
        cases.append(
            {
                "id": question.id,
                "query": question.query,
                "before": label(study, before),
                "after": label(study, after),
                "change": change,
                "hits_before": relevant_hits(base, before),
                "hits_after": relevant_hits(candidate, after),
            }
        )
    # Show an improvement and a regression where available, with deterministic tie breaking.
    cases.sort(key=lambda x: (float(x["change"] or 0), str(x["id"])))
    if len(cases) < 2:
        return cases
    loss = cases[:1] if float(cases[0]["change"] or 0) < 0 else []
    win = cases[-1:] if float(cases[-1]["change"] or 0) > 0 else []
    return win + loss


def load_round(
    directory: Path, study: str, trial: int, provenance: list[dict[str, object]]
) -> list[Result]:
    combined: list[Result] = []
    for name in [study, FUSION[study]] if study in FUSION else [study]:
        path = archive(directory, name, trial)
        loaded = read_trial(path, name)
        first = reports(loaded[0])[0]
        run = loaded[0].run
        provenance.append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "run_ids": [r.run.id for r in loaded if r.run],
                "dataset_sha256": first.dataset_sha256,
                "corpus_sha256": first.corpus_sha256,
                "experiment": str(CONFIGS[name].relative_to(ROOT.parent)),
                "dataset": run.dataset if run else None,
                "query_limit": run.query_limit if run else None,
                "sampling_seed": run.sampling_seed if run else None,
                "git_dirty": run.environment.git_dirty if run and run.environment else None,
            }
        )
        combined.extend(loaded)
    return combined


@app.command()
def analyze(directory: Path) -> None:
    """Summarize completed trials without connecting to PostgreSQL."""
    output = directory / "results"
    output.mkdir(exist_ok=True)
    scores: list[Row] = []
    differences: list[Row] = []
    times: list[Row] = []
    cases: dict[str, list[Row]] = {}
    provenance: list[dict[str, object]] = []
    models: dict[str, dict[str, str]] = {}
    run_ids: set[str] = set()
    environment = None
    for study in (*TESTS, *SWEEPS):
        count = TRIALS if study in TESTS else 1
        rounds: list[list[Report]] = []
        for trial in range(1, count + 1):
            loaded = load_round(directory, study, trial, provenance)
            rows: list[Report] = []
            for result in loaded:
                run = result.run
                if run is None:
                    raise ValueError(f"No run metadata in {study}")
                if run.id in run_ids:
                    raise ValueError(f"Reused run {run.id} in {study}")
                run_ids.add(run.id)
                if run.environment is None:
                    raise ValueError(f"No environment metadata in {study}")
                # Local output files can change git status between successive trials.
                current = run.environment.model_dump(exclude={"git_dirty"})
                if environment is None:
                    environment = current
                if current != environment:
                    raise ValueError(f"Environment changed in {study}")
                for report in reports(result):
                    if report.performance:
                        for model in (report.performance.embeddings, report.performance.reranker):
                            if model:
                                settings = {"revision": model.revision, "device": model.device}
                                if models.setdefault(model.model, settings) != settings:
                                    raise ValueError(f"Model settings changed in {study}")
                    rows.append(report)
                    times.append(timing(study, trial, report, run))
            first = rows[0]
            if not all(
                r.dataset_sha256 == first.dataset_sha256 and r.corpus_sha256 == first.corpus_sha256
                for r in rows
            ):
                raise ValueError(f"Mixed inputs in {study}")
            rounds.append(rows)
            if trial == 1:
                title = TITLES[study] + (" · Trial 1" if study in TESTS else " · SciFact training")
                (directory / f"{study}.html").write_text(
                    sdk.export(loaded, title=title), encoding="utf-8"
                )
        scores.extend(summarize_trials(study, group) for group in zip(*rounds, strict=True))
        for before, after in contrasts(study, rounds[0]):
            differences.append(paired(study, before, after))
            if study in TESTS and (label(study, before), label(study, after)) in {
                ("bm25", "hybrid"),
                ("hybrid", "rerank"),
                ("hybrid", "hybrid-k10"),
            }:
                cases.setdefault(study, []).extend(examples(study, before, after))
    write_csv(output / "scores.csv", scores)
    write_csv(output / "paired.csv", differences)
    write_csv(output / "timings.csv", times)
    manifest = {
        "threads": THREADS,
        "environment": environment,
        "models": models,
        "inputs": provenance,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    data: dict[str, object] = {"scores": scores, "paired": differences, "examples": cases}
    data.update(diagnostics(output))
    render(directory / "index.html", data)
    typer.echo(f"Saved {directory / 'index.html'} and {output}")


def render(path: Path, data: dict[str, object]) -> None:
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "overview.html").read_text(encoding="utf-8")
    path.write_text(template.replace("{{STUDY}}", payload), encoding="utf-8", newline="\n")


SUPPLEMENTS = ("slices", "cases", "depths", "context")


def diagnostics(directory: Path) -> dict[str, list[dict[str, str]]]:
    return {
        name: list(
            csv.DictReader((directory / f"{name}.csv").read_text(encoding="utf-8").splitlines())
        )
        for name in SUPPLEMENTS
        if (directory / f"{name}.csv").is_file()
    }


@app.command()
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

    example = sdk.load(EXPERIMENTS / "technical-support/baseline.json")
    render(
        output,
        {
            "scores": rows("scores.csv"),
            "paired": rows("paired.csv"),
            "examples": {},
            **diagnostics(ROOT / "results"),
            "downloads": files,
            "example": sdk.export(example, title="Equipment manuals · Example"),
        },
    )


if __name__ == "__main__":
    app()
