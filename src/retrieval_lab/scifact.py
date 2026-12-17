"""BEIR SciFact corpus and test judgments."""

import csv
import hashlib
import json
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from retrieval_lab.models import Document, Question

_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
_SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


def download() -> Path:
    path = Path(".retrieval-lab/scifact.zip")
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
            raise ValueError(f"Invalid SciFact checksum. Remove {path} before retrying.")
        return path

    path.parent.mkdir(exist_ok=True)
    with urlopen(_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != _SHA256:
        raise ValueError("Downloaded SciFact archive failed checksum validation")
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_bytes(data)
        temporary.replace(path)
    return path


def load() -> tuple[list[Document], list[Question]]:
    with ZipFile(download()) as archive:
        judgments: dict[str, dict[str, int]] = {}
        with archive.open("scifact/qrels/test.tsv") as labels:
            for row in csv.DictReader(TextIOWrapper(labels, encoding="utf-8"), delimiter="\t"):
                judgments.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
        with archive.open("scifact/queries.jsonl") as queries:
            texts = {row["_id"]: row["text"] for row in map(json.loads, queries)}
        questions = [
            Question(id=query_id, query=texts[query_id], relevance=grades)
            for query_id, grades in judgments.items()
        ]
        with archive.open("scifact/corpus.jsonl") as corpus:
            documents = [
                Document(id=row["_id"], text=f"{row['title']}\n{row['text']}")
                for row in map(json.loads, corpus)
            ]
    return documents, questions
