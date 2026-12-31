"""Separate source provenance, local byte digests, and the normalized evaluation sample."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from retrieval_lab.ingestion import document_paths
from retrieval_lab.models import Digest, Document, NonBlank, Question


class Provenance(BaseModel):
    """Optional provenance.json. Preparation instructions are descriptive and never executed."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    sources: dict[NonBlank, Digest] = Field(
        description="Source URL or name mapped to the SHA-256 of the downloaded file."
    )
    preparation: NonBlank
    license: NonBlank | None = None


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["jsonl", "directory", "workspace", "beir"]
    documents: str | None
    dataset: str
    document_count: int
    question_count: int
    selected_count: int
    raw_sha256: dict[str, Digest]
    corpus_sha256: Digest
    dataset_sha256: Digest
    sections_sha256: Digest
    provenance: Provenance | None = None


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tree(directory: Path, files: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(_digest(path)))
    return digest.hexdigest()


def code_fingerprint() -> str:
    """Identify the Python sources in both editable installs and installed wheels."""
    package = Path(__file__).resolve().parent
    return _tree(package, package.rglob("*.py"))


def fingerprint(records: Sequence[BaseModel]) -> str:
    digest = hashlib.sha256()
    for record in records:
        line = json.dumps(
            record.model_dump(
                mode="json", exclude={"section_starts"} if isinstance(record, Document) else set()
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
        digest.update((line + "\n").encode())
    return digest.hexdigest()


def section_fingerprint(ordered: list[Document]) -> str:
    """Track heading changes separately from normalized document text."""
    sections = hashlib.sha256()
    for doc in ordered:
        sections.update(f"{doc.id!r} {doc.section_starts}\n".encode())
    return sections.hexdigest()


def manifest(
    root: Path,
    dataset: str,
    documents: str | None,
    corpus: list[Document],
    questions: list[Question],
    *,
    available: int,
    archive: Path | None = None,
) -> DatasetManifest:
    raw: dict[str, str] = {}
    provenance = None
    if archive:
        kind = "beir"
        raw["archive"] = _digest(archive)
    else:
        raw["questions"] = _digest((root / dataset).resolve())
        kind = "workspace"
        if documents:
            source = (root / documents).resolve()
            if source.is_dir():
                kind = "directory"
                raw["document_tree"] = _tree(source, document_paths(source))
            else:
                kind = "jsonl"
                raw["documents"] = _digest(source)
        path = root / "provenance.json"
        if path.is_file():
            provenance = Provenance.model_validate_json(path.read_bytes())
    ordered = sorted(corpus, key=lambda d: d.id)
    return DatasetManifest(
        kind=kind,
        dataset=dataset,
        documents=documents,
        document_count=len(corpus),
        question_count=available,
        selected_count=len(questions),
        raw_sha256=raw,
        corpus_sha256=fingerprint(ordered),
        dataset_sha256=fingerprint(questions),
        sections_sha256=section_fingerprint(ordered),
        provenance=provenance,
    )
