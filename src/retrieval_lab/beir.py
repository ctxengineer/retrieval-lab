"""Checksum-verified BEIR collections and labeled query splits."""

import csv
import hashlib
import json
from http.client import HTTPException
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from retrieval_lab.errors import DatasetError
from retrieval_lab.models import Document, Question
from retrieval_lab.retries import retry_io, transient_download

Collection = Literal["scifact", "nfcorpus"]

_SHA256 = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
}
_SPLITS = {"scifact": {"train", "test"}, "nfcorpus": {"train", "dev", "test"}}


def resolve(dataset: str) -> tuple[Collection, str] | None:
    name, separator, split = dataset.partition(":")
    if name != "scifact" and name != "nfcorpus":
        return None
    if not separator:
        split = "test"
    if split not in _SPLITS[name]:
        raise ValueError(f"Unknown {name} split {split!r}. Choose {sorted(_SPLITS[name])}.")
    return name, split


def download(name: Collection) -> Path:
    if name not in _SHA256:
        raise ValueError(f"Unsupported BEIR collection: {name}")
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    return verified_download(url, f"{name}.zip", _SHA256[name])


def cached(name: str) -> Path | None:
    """Check the local archive without downloading or modifying it."""
    return _verified_path(f"{name}.zip", _SHA256[name])


def _verified_path(filename: str, checksum: str) -> Path | None:
    path = Path(".retrieval-lab") / filename
    if path.exists():
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != checksum:
            raise DatasetError(f"Invalid {filename} checksum. Remove {path} before retrying.")
        return path

    return None


def verified_download(url: str, filename: str, checksum: str) -> Path:
    if existing := _verified_path(filename, checksum):
        return existing
    path = Path(".retrieval-lab") / filename
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        try:
            actual = retry_io(lambda: _download(url, temporary), transient_download)
        except (URLError, HTTPException, ConnectionError, TimeoutError) as exc:
            raise DatasetError(f"Cannot download {filename}: {exc}") from exc
        if actual != checksum:
            raise DatasetError(f"Downloaded {filename} archive failed checksum validation")
        temporary.replace(path)
    return path


def _download(url: str, target: Path) -> str:
    digest = hashlib.sha256()
    with urlopen(url, timeout=60) as response, target.open("wb") as output:
        while block := response.read(1024 * 1024):
            digest.update(block)
            output.write(block)
        if getattr(response, "length", None):
            raise ConnectionError("Incomplete download")
    return digest.hexdigest()


def load(name: Collection, split: str) -> tuple[list[Document], list[Question]]:
    return read_archive(download(name), name, split)


def read_archive(path: Path, name: Collection, split: str) -> tuple[list[Document], list[Question]]:
    with ZipFile(path) as archive:
        judgments: dict[str, dict[str, int]] = {}
        with archive.open(f"{name}/qrels/{split}.tsv") as labels:
            for row in csv.DictReader(TextIOWrapper(labels, encoding="utf-8"), delimiter="\t"):
                judgments.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
        with archive.open(f"{name}/queries.jsonl") as queries:
            texts = {row["_id"]: row["text"] for row in map(json.loads, queries)}
        questions = [
            Question(id=query_id, query=texts[query_id], relevance=grades)
            for query_id, grades in judgments.items()
        ]
        with archive.open(f"{name}/corpus.jsonl") as corpus:
            documents = [
                Document(id=row["_id"], text=f"{row['title']}\n{row['text']}")
                for row in map(json.loads, corpus)
            ]
    return documents, questions


def datasets() -> dict[str, list[str]]:
    return {name: sorted(splits) for name, splits in _SPLITS.items()}
