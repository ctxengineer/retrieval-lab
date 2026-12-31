"""Validated experiment definitions and repeatable parameter grids."""

import hashlib
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import get_close_matches
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
from typing import Literal, Self
from uuid import uuid4

from pydantic import ConfigDict, Field, model_validator
from pydantic.config import JsonDict

from retrieval_lab import beir, storage
from retrieval_lab.evaluation import benchmark
from retrieval_lab.ingestion import DocumentRecord, read_inputs
from retrieval_lab.manifest import DatasetManifest, code_fingerprint, manifest
from retrieval_lab.models import (
    BenchmarkConfig,
    BenchmarkParameters,
    Comparison,
    Document,
    Environment,
    NonBlank,
    Question,
    Report,
    RunInfo,
    Strategy,
)
from retrieval_lab.progress import Progress, silent


def _sweep_schema(schema: JsonDict) -> None:
    fields = BenchmarkParameters.model_json_schema()["properties"]
    properties: JsonDict = {}
    for key, field in fields.items():
        # Prices are optional on the base procedure, but a sweep needs concrete values.
        item = field["anyOf"][0] if "anyOf" in field else field
        properties[key] = {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {k: v for k, v in item.items() if k not in {"title", "default"}},
        }
    schema.update(properties=properties, additionalProperties=False)


def validate_sweep_key(key: str) -> None:
    fields = BenchmarkParameters.model_fields
    if key not in fields:
        matches = get_close_matches(key, fields, n=1)
        hint = f" Try {matches[0]}." if matches else ""
        raise ValueError(f"Unknown sweep parameter {key!r}.{hint} Choose from {', '.join(fields)}.")


class Procedure(BenchmarkParameters):
    command: Literal["run"] = "run"
    model_config = ConfigDict(strict=True)

    name: NonBlank = "benchmark"
    dataset: NonBlank
    documents: NonBlank | None = None
    query_limit: int | None = Field(default=None, gt=0)
    strategies: list[Strategy] = Field(default_factory=lambda: ["bm25"])
    sweep: dict[str, list[int | float | str]] = Field(
        default_factory=dict, json_schema_extra=_sweep_schema
    )

    @model_validator(mode="after")
    def validate_inputs(self) -> Self:
        if beir.resolve(self.dataset) and self.documents:
            raise ValueError(f"{self.dataset} supplies its own corpus")
        for key, values in self.sweep.items():
            validate_sweep_key(key)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"Sweep {key} needs a nonempty list of distinct values")
        return self

    def configurations(self) -> list[BenchmarkConfig]:
        base = self.model_dump(include=set(BenchmarkParameters.model_fields))
        configs: list[BenchmarkConfig] = []
        # JSON object order is not significant. Keep sweep indices stable after a round trip.
        keys = [key for key in BenchmarkParameters.model_fields if key in self.sweep]
        for values in product(*(self.sweep[key] for key in keys)):
            params = base | dict(zip(keys, values, strict=True))
            config = BenchmarkConfig.model_validate(params, strict=True)
            config.validate_for(self.strategies)
            configs.append(config)
        return configs


Experiment = Procedure  # Original SDK spelling.


def init_experiment(directory: Path, *, jsonl: bool = False) -> None:
    """Initialize only a new or empty experiment directory."""
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"Choose a new or empty experiment directory. {directory} is in use.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results").mkdir()
    text = "Error E104 means the controller lost contact with its sensor."
    if jsonl:
        record = DocumentRecord(id="controller", text=text)
        (directory / "documents.jsonl").write_text(
            record.model_dump_json() + "\n", encoding="utf-8"
        )
    else:
        documents = directory / "documents"
        documents.mkdir()
        (documents / "controller.md").write_text(text + "\n", encoding="utf-8")
    (directory / "questions.jsonl").write_text(
        '{"id":"q1","query":"E104","relevance":{"controller":1}}\n', encoding="utf-8"
    )


def environment_info() -> Environment:
    packages = ("retrieval-lab", "numpy", "bm25s", "torch", "sentence-transformers", "pgvector")
    environment = Environment(
        system=platform.system(),
        machine=platform.machine(),
        logical_cpus=os.cpu_count(),
        python=platform.python_version(),
        versions={key: version(key) for key in packages},
        code_sha256=code_fingerprint(),
    )
    # Wheels need not be installed in a checkout. Never attribute a caller's repo to the package.
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists() and (root / "src/retrieval_lab").is_dir():
        try:
            environment.git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
            environment.git_dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL
                )
            )
        except (OSError, subprocess.CalledProcessError):
            pass
    return environment


def _peak_rss_mib() -> float | None:
    if sys.platform == "win32":
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


@dataclass(frozen=True)
class Prepared:
    documents: list[Document]
    questions: list[Question]
    manifest: DatasetManifest


def prepare_inputs(
    experiment: Procedure,
    root: Path,
    expected: Report | None = None,
    *,
    resampling: bool = False,
    cached_archive: Path | None = None,
    workspace: list[Document] | None = None,
    previous: DatasetManifest | None = None,
) -> Prepared:
    """Validate the same sample for preflight and execution."""
    archive = None
    if source := beir.resolve(experiment.dataset):
        archive = cached_archive or beir.download(source[0])
        documents, questions = beir.read_archive(archive, *source)
    else:
        corpus: Path | list[Document]
        if experiment.documents:
            corpus = (root / experiment.documents).resolve()
        elif workspace is not None:
            corpus = workspace
        else:
            with storage.workspace() as connection:
                corpus = storage.load_documents(connection)
        inputs = read_inputs((root / experiment.dataset).resolve(), corpus)
        inputs.issues.require_valid()
        documents, questions = inputs.documents, inputs.questions
    available = len(questions)
    if experiment.query_limit is not None:
        if experiment.query_limit > len(questions):
            raise ValueError(f"query_limit exceeds the {len(questions)} available questions")
        # Select once per sweep, independent of input order and Python's process hash seed.
        questions = sorted(
            questions,
            key=lambda q: hashlib.sha256(f"{experiment.seed}:{q.id}".encode()).digest(),
        )[: experiment.query_limit]

    data = manifest(
        root,
        experiment.dataset,
        experiment.documents,
        documents,
        questions,
        available=available,
        archive=archive,
    )
    if expected and (
        data.corpus_sha256 != expected.corpus_sha256
        or (not resampling and data.dataset_sha256 != expected.dataset_sha256)
    ):
        raise ValueError(
            "Replay inputs changed. Start a new run for a different corpus or dataset."
        )
    if previous and (
        data.sections_sha256 != previous.sections_sha256 or data.raw_sha256 != previous.raw_sha256
    ):
        raise ValueError("Replay inputs changed. Check get manifest or start a new run.")
    return Prepared(documents, questions, data)


def workload(spec: Procedure, queries: int) -> dict[str, int]:
    configs = spec.configurations()
    return {
        "configurations": len(configs),
        "timed_searches": len(configs) * len(spec.strategies) * queries,
        "warmup_searches": len(configs) * len(spec.strategies),
        "max_rerank_pairs": (queries + 1) * sum(c.rerank_count for c in configs)
        if "rerank" in spec.strategies
        else 0,
    }


def run_experiment(
    experiment: Experiment,
    configs: list[BenchmarkConfig],
    *,
    root: Path = Path("."),
    expected: Report | None = None,
) -> list[Report | Comparison]:
    inputs = prepare_inputs(experiment, root, expected)
    results: list[Report | Comparison] = []
    for result in run_prepared(experiment, configs, inputs):
        with storage.workspace() as connection:
            storage.save_report(connection, result)
        results.append(result)
    return results


def run_prepared(
    experiment: Procedure,
    configs: list[BenchmarkConfig],
    inputs: Prepared,
    progress: Progress = silent,
    *,
    completed: int = 0,
    environment: Environment | None = None,
) -> Iterator[Report | Comparison]:
    documents, questions = inputs.documents, inputs.questions
    environment = environment or environment_info()
    for number, config in enumerate(configs[completed:], completed + 1):
        progress("configuration", number, len(configs))
        started = datetime.now(UTC)
        start, cpu = perf_counter(), process_time()
        result = benchmark(documents, questions, config, experiment.strategies, progress)
        elapsed, cpu_s = perf_counter() - start, process_time() - cpu
        reports = result.reports if isinstance(result, Comparison) else [result]
        embeddings = [
            r.performance.embeddings for r in reports if r.performance and r.performance.embeddings
        ]
        # Source indexes are shared, query embeddings are computed per pipeline.
        tokens = sum(e.query_tokens for e in embeddings)
        if embeddings:
            tokens += embeddings[0].index_tokens
        result.run = RunInfo(
            id=uuid4().hex[:12],
            name=f"{experiment.name}-{number:03d}" if experiment.sweep else experiment.name,
            created_at=started,
            environment=environment,
            dataset=Path(experiment.dataset).name,
            query_limit=experiment.query_limit,
            sampling_seed=experiment.seed if experiment.query_limit is not None else None,
            strategies=experiment.strategies,
            config=config,
            elapsed_s=elapsed,
            cpu_s=cpu_s,
            process_peak_rss_mib=_peak_rss_mib(),
            embedding_tokens=tokens,
            compute_usd=elapsed * config.hourly_usd / 3600
            if config.hourly_usd is not None
            else None,
            embedding_usd=tokens * config.embedding_usd_per_million / 1e6
            if config.embedding_usd_per_million is not None
            else None,
        )
        yield result
