"""Filesystem-backed, append-only experiment results. No workspace connection required."""

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from pydantic import BaseModel, TypeAdapter, ValidationError

from retrieval_lab.artifacts import (
    ARTIFACT,
    HISTORY,
    AnyArtifact,
    ExecutionId,
    HistoryArtifact,
    IndexArtifact,
    Procedure,
    load_artifact,
    parse_record,
    procedure_id,
    reports,
    retrieval_results,
)
from retrieval_lab.errors import ArtifactError
from retrieval_lab.exports import Result
from retrieval_lab.indexing import IndexProcedure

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


class _Header(BaseModel):
    # Ignore large results until the ID matches. Manifests can contain procedure IDs too.
    schema_version: int
    id: ExecutionId
    procedure_id: str


def _header(data: bytes) -> _Header | None:
    try:
        return _Header.model_validate_json(data)
    except ValidationError:
        return None


def check_export_path(path: Path) -> None:
    # Study archives can be hard links. The filename alone cannot identify a run.
    if path.is_file() and _header(path.read_bytes()):
        raise ArtifactError("Cannot overwrite an experiment artifact")


def write_export(path: Path, content: str) -> None:
    """Replace a completed export without truncating any other links to the file."""
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "export"
        staged.write_text(content, encoding="utf-8", newline="")
        check_export_path(path)
        staged.replace(path)


def _entries[T: AnyArtifact | HistoryArtifact](
    adapter: TypeAdapter[T], directory: Path | None, prefix: str = ""
) -> Iterator[tuple[Path, T]]:
    for experiment in experiments(directory):
        for path in sorted((experiment / "results").glob("*.json")):
            named_by_id = re.fullmatch("[0-9a-f]{32}", path.stem) is not None
            if named_by_id and not path.stem.startswith(prefix):
                continue
            data = path.read_bytes()
            header = _header(data)
            if not named_by_id and (header is None or not header.id.startswith(prefix)):
                continue
            # Exclude unsupported versions from discovery. Direct reads fail validation.
            if header and header.schema_version != 2 and not prefix:
                continue
            artifact = parse_record(data, adapter)
            if named_by_id and artifact.id != path.stem:
                raise ArtifactError(f"Artifact ID does not match {path}")
            yield path, artifact


def entries(directory: Path | None = None, prefix: str = "") -> Iterator[tuple[Path, AnyArtifact]]:
    return _entries(ARTIFACT, directory, prefix)


def history(directory: Path | None = None) -> Iterator[tuple[Path, HistoryArtifact]]:
    return _entries(HISTORY, directory)


def _artifact(reference: str, directory: Path | None = None) -> tuple[Path, AnyArtifact]:
    if not reference.startswith("@"):
        path = Path(reference)
        return path, load_artifact(path)
    prefix = reference[1:]
    if not re.fullmatch("[a-f0-9]{1,32}", prefix):
        raise ArtifactError("Use @ followed by a hexadecimal artifact ID or prefix")
    matches = entries(directory, prefix)
    match = next(matches, None)
    if match is None:
        raise ArtifactError(f"Unknown artifact {reference}. Check history or specify --experiment.")
    if next(matches, None) is not None:
        raise ArtifactError(f"Ambiguous artifact {reference}. Use a longer ID or --experiment.")
    return match


def select_number(runs: list[Result], selector: str) -> int:
    """Resolve one-based ordinals and run names and IDs in report exports."""
    if selector.isdecimal():
        number = int(selector)
        if 1 <= number <= len(runs):
            return number
    else:
        matches = [
            n
            for n, item in enumerate(runs, 1)
            if item.run and selector in (item.run.name, item.run.id)
        ]
        if len(matches) == 1:
            return matches[0]
    raise ArtifactError(
        f"Unknown or ambiguous configuration #{selector}. Use #1 through #{len(runs)}."
    )


@dataclass(frozen=True)
class Selection:
    """A view onto a stored artifact. Selecting a configuration never rewrites the record."""

    path: Path
    artifact: AnyArtifact
    number: int | None = None

    @property
    def ref(self) -> str:
        return self.artifact.ref + (f"#{self.number}" if self.number else "")

    @property
    def procedure(self) -> Procedure | IndexProcedure:
        if self.number is None or isinstance(self.artifact, IndexArtifact):
            return self.artifact.procedure
        original = self.artifact.procedure
        config = reports(self.artifact.result.runs[self.number - 1])[0].config
        values: dict[str, object] = original.model_dump() | config.model_dump()
        values["sweep"] = {}
        if original.query_limit and config.seed != original.seed:
            # The base seed picked the shared questions. The swept seed only controls resampling.
            values.update(seed=original.seed, sweep={"seed": [config.seed]})
        return Procedure.model_validate(values)

    def configurations(self) -> Iterator["Selection"]:
        if self.number or len(self.runs()) == 1:
            yield self
        else:
            for n in range(1, len(self.runs()) + 1):
                yield Selection(self.path, self.artifact, n)

    @property
    def configuration_id(self) -> str:
        """Hash the effective procedure, preserving the seed used to sample the queries."""
        if len(self.runs()) != 1:
            raise ArtifactError("Select a single configuration with #N")
        selected = self if self.number else Selection(self.path, self.artifact, 1)
        return procedure_id(selected.procedure)

    def runs(self, *, require_queries: bool = False) -> list[Result]:
        if isinstance(self.artifact, IndexArtifact):
            raise ArtifactError("Index results require get metrics or get result")
        runs = retrieval_results(self.artifact) if require_queries else self.artifact.result.runs
        return [runs[self.number - 1]] if self.number else runs


def resolve(reference: str, directory: Path | None = None) -> Selection:
    key, sep, selector = reference.partition("#")
    path, artifact = _artifact(key, directory)
    if not sep:
        return Selection(path, artifact)
    if isinstance(artifact, IndexArtifact):
        raise ArtifactError("Index artifacts do not contain retrieval configurations")
    return Selection(path, artifact, select_number(artifact.result.runs, selector))
