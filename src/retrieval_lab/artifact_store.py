"""Filesystem-backed, append-only experiment results. No workspace connection required."""

import os
import re
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from retrieval_lab.artifacts import AnyArtifact, load_artifact

DEFAULT_EXPERIMENT = Path("experiments/retrieval-strategies")


def save(artifact: AnyArtifact, experiment: Path) -> Path:
    directory = experiment / "results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{artifact.id}.json"
    # Publish a complete file in one operation. Unlike rename, link never replaces an existing ID.
    with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8") as temporary:
        temporary.write(artifact.model_dump_json() + "\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)
    return path


def experiments(directory: Path | None = None) -> list[Path]:
    if directory is not None:
        return [directory]
    if Path("results").is_dir():
        return [Path(".")]
    return sorted(p.parent for p in Path("experiments").glob("*/results") if p.is_dir())


def entries(directory: Path | None = None, prefix: str = "") -> Iterator[tuple[Path, AnyArtifact]]:
    for experiment in experiments(directory):
        for path in sorted((experiment / "results").glob("*.json")):
            if re.fullmatch("[0-9a-f]{32}", path.stem):
                if not path.stem.startswith(prefix):
                    continue
                artifact = load_artifact(path)
                if artifact.id != path.stem:
                    raise ValueError(f"Artifact ID does not match {path}")
            else:
                # Published runs can have friendly names alongside unrelated JSON (manifests).
                with path.open("rb") as stream:
                    if b'"procedure_id"' not in stream.read(1024):
                        continue
                artifact = load_artifact(path)
            if artifact.id.startswith(prefix):
                yield path, artifact


def resolve(reference: str, directory: Path | None = None) -> tuple[Path, AnyArtifact]:
    if not reference.startswith("@"):
        path = Path(reference)
        return path, load_artifact(path)
    prefix = reference[1:]
    if not re.fullmatch("[a-f0-9]{1,32}", prefix):
        raise ValueError("Use @ followed by a hexadecimal artifact ID or prefix")
    matches = entries(directory, prefix)
    match = next(matches, None)
    if match is None:
        raise ValueError(f"Unknown artifact {reference}. Check history or specify --experiment.")
    if next(matches, None) is not None:
        raise ValueError(f"Ambiguous artifact {reference}. Use a longer ID or --experiment.")
    return match
