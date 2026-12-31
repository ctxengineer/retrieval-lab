# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb==1.4.4"]
# ///
"""Build a chronological Stack Overflow duplicate-title benchmark."""

import argparse
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

import duckdb

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".retrieval-lab" / HERE.name
BASE = "https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/optimized"
FILES = {
    "posts": "posts/2008",
    "titles": "posthistory/2008",
    "later": "posthistory/2009",
    "links": "postlinks",
}
SAMPLE = 384


class Candidate(NamedTuple):
    post: int
    title: str
    author: int
    asked: str
    answer: int
    answered: str


class Duplicate(NamedTuple):
    post: int
    title: str
    author: int
    asked: str
    targets: list[int]
    link_dates: list[str]


def checked_source(key: str, sources: dict[str, str]) -> Path:
    url = f"{BASE}/{key}.parquet"
    digest = sources[url]
    target = CACHE / (key.replace("/", "-") + ".parquet")
    if not target.exists():
        temporary = target.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "3",
                "-C",
                "-",
                url,
                "-o",
                temporary,
            ],
            check=True,
        )
    else:
        temporary = target
    with temporary.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Failed SHA-256 verification for {temporary}")
    if temporary != target:
        temporary.rename(target)
    return target


def load() -> tuple[dict[int, Candidate], list[Duplicate]]:
    sources: dict[str, str] = json.loads((HERE / "provenance.json").read_bytes())["sources"]
    with duckdb.connect(config={"threads": 2, "timezone": "UTC"}) as db:
        for name, key in FILES.items():
            db.read_parquet(str(checked_source(key, sources))).create_view(name)
        db.execute("""
            CREATE TABLE candidates AS
            SELECT q.Id, decode(t.Text) AS title, t.UserId,
                   q.CreationDate::VARCHAR AS asked, a.Id AS answer,
                   a.CreationDate::VARCHAR AS answered
            FROM posts q
            JOIN titles t ON q.Id = t.PostId AND q.CreationDate = t.CreationDate
            JOIN posts a ON q.Id = try_cast(decode(a.ParentId) AS INTEGER)
            WHERE q.PostTypeId = 1 AND t.PostHistoryTypeId = 1 AND a.PostTypeId = 2
              AND decode(t.ContentLicense) = 'CC BY-SA 2.5'
              AND regexp_matches(decode(t.Text), '[[:alnum:]]')
              AND q.CreationDate <= a.CreationDate AND a.CreationDate < '2009-01-01'
            QUALIFY row_number() OVER (PARTITION BY q.Id ORDER BY a.CreationDate, a.Id) = 1
        """)
        rows = db.execute("SELECT * FROM candidates ORDER BY Id").fetchall()
        docs: dict[int, Candidate] = {row[0]: Candidate(*row) for row in rows}
        pairs = db.execute("""
            SELECT s.PostId, decode(s.Text), s.UserId, s.CreationDate::VARCHAR,
                   list(c.Id ORDER BY c.Id), list(l.CreationDate::VARCHAR ORDER BY c.Id)
            FROM later s JOIN links l ON s.PostId = l.PostId
            JOIN candidates c ON l.RelatedPostId = c.Id
            WHERE s.PostHistoryTypeId = 1 AND l.LinkTypeId = 3 AND s.PostId <> c.Id
              AND decode(s.ContentLicense) = 'CC BY-SA 2.5'
              AND s.CreationDate >= '2009-01-01' AND s.CreationDate < '2010-01-01'
              AND l.CreationDate >= s.CreationDate
            GROUP BY s.PostId, s.Text, s.UserId, s.CreationDate
            ORDER BY sha256('so-2009:' || s.PostId::VARCHAR), s.PostId
        """).fetchall()
        return docs, [Duplicate(*row) for row in pairs]


def words(title: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", title.casefold()))


def sample(docs: dict[int, Candidate], pool: list[Duplicate]) -> list[Duplicate]:
    seen = {words(d.title) for d in docs.values()}
    targets: set[int] = set()
    selected: list[Duplicate] = []
    for row in pool:
        tokens = words(row.title)
        if row.post in docs or tokens in seen or not targets.isdisjoint(row.targets):
            continue
        selected.append(row)
        seen.add(tokens)
        targets.update(row.targets)
        if len(selected) == SAMPLE:
            return selected
    raise ValueError(f"Only {len(selected)} eligible queries")


def save(path: Path, text: str) -> None:
    data = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing input differs at {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-html",
        action="store_true",
        help="Also rebuild the original HTML corpus for old artifact references.",
    )
    legacy = parser.parse_args().legacy_html
    CACHE.mkdir(parents=True, exist_ok=True)
    docs, pool = load()
    selected = sample(docs, pool)
    text = "".join(
        json.dumps({"id": str(doc.post), "text": doc.title.strip()}, ensure_ascii=False) + "\n"
        for doc in docs.values()
    )
    save(HERE / "documents.jsonl", text)
    if legacy:
        corpus = HERE / "documents"
        corpus.mkdir(exist_ok=True)
        for doc in docs.values():
            title = f"<p>{html.escape(doc.title.strip())}</p>\n"
            save(corpus / f"{doc.post}.html", title)
    authors: list[str] = []
    for item in [*docs.values(), *selected]:
        authors.append(
            json.dumps(
                {
                    "url": f"https://stackoverflow.com/q/{item.post}",
                    "user_id": item.author,
                    "license": "CC BY-SA 2.5",
                }
            )
        )
    questions: list[str] = []
    labels: list[str] = []
    for row in selected:
        query = set(words(row.title))
        overlap = max(
            len(query & target) / len(query | target)
            for key in row.targets
            if (target := set(words(docs[key].title)))
        )
        questions.append(
            json.dumps(
                {
                    "id": str(row.post),
                    "query": row.title.strip(),
                    "relevance": {str(key): 1 for key in row.targets},
                }
            )
        )
        labels.append(
            json.dumps(
                {
                    "id": str(row.post),
                    "asked": row.asked,
                    "overlap": overlap,
                    "linked": row.link_dates,
                    "targets": [docs[key]._asdict() for key in row.targets],
                }
            )
        )
    save(HERE / "attribution.jsonl", "\n".join(authors) + "\n")
    save(HERE / "labels.jsonl", "\n".join(labels) + "\n")
    data = "\n".join(questions) + "\n"
    save(HERE / "questions.jsonl", data)
    print(f"{len(docs)} documents, {len(selected)} queries from {len(pool)} linked sources")
    print("Documents SHA-256", hashlib.sha256(text.encode()).hexdigest())
    print("Questions SHA-256", hashlib.sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    main()
