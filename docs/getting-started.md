# Getting started with Retrieval Lab

Run the commands from the repository root in Bash or Zsh. Install uv to
set up Python 3.13 and the project dependencies. For live searches and
the full test suite, use Docker Compose or PostgreSQL with pgvector.

## Inspect a saved ranking

Install the locked dependencies and activate the virtual environment.
The saved technical support benchmark includes rankings for five questions.
You can inspect them offline after installation.

```bash
uv sync --locked
source .venv/bin/activate
retrieval-lab inspect experiments/technical-support/results/baseline.json --query q5
```

For `q5`, BM25 returns no matches. Vector search ranks the fault reference
first. Use this example to check that the CLI can read saved results before
starting PostgreSQL.

## Start PostgreSQL

```bash
docker compose up --detach --wait db
retrieval-lab doctor
```

Check the PostgreSQL and pgvector entries in the output. The first live
vector or reranking run may download model weights. To check the database
with a keyword search, run the [BM25 example](cli.md#run-bm25).

The Compose service listens on `127.0.0.1:55432`. By default, the application
and tests both connect to the `retrieval_lab` database there. Each reads its
own environment variable.

| Variable | Used by |
| --- | --- |
| `RETRIEVAL_LAB_DATABASE_URL` | Live CLI and Python SDK runs |
| `RETRIEVAL_LAB_TEST_POSTGRES_URL` | Tests that use PostgreSQL |

If you set `POSTGRES_PORT` or `POSTGRES_PASSWORD` for Compose, update each
connection URL that uses the service. Set the password before the first
startup because PostgreSQL keeps the initialized credentials in its volume.

## Configure a test database

The default setup works with the Compose database. Each database-backed
test creates a uniquely named schema, uses it for the test’s connections
and drops it during teardown. Tests can still share database-wide objects
such as the `vector` extension.

For a separate test database on the same Compose server, run these commands
once with the default Compose credentials.

```bash
docker compose exec -T db createdb -U retrieval_lab retrieval_lab_test
docker compose exec -T db psql -U retrieval_lab -d retrieval_lab_test \
  -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public'
```

Set the test URL in each shell where you run the suite. The application
continues to use its own database.

```bash
export RETRIEVAL_LAB_TEST_POSTGRES_URL='postgresql+psycopg://retrieval_lab:retrieval_lab@127.0.0.1:55432/retrieval_lab_test'
uv run --locked pytest tests/test_cli.py::test_benchmark_workflow
```

For an existing PostgreSQL server, substitute its host, port, credentials
and database name. The test role needs permission to connect, create schemas
and use the `vector` extension in `public`. If the role cannot enable the
extension, ask the database owner to enable it in the test database first.

If pytest connects to the default database unexpectedly, check that you
exported `RETRIEVAL_LAB_TEST_POSTGRES_URL` in the same shell. Setting only
`RETRIEVAL_LAB_DATABASE_URL` changes the application connection.

## Verify a change

The report export test runs offline against saved rankings.

```bash
uv run --locked pytest tests/test_cli.py::test_offline_report_exports
```

For the full suite, keep PostgreSQL running and allow network access for
the first model download.

```bash
uv run --locked ruff format --check
uv run --locked ruff check
uv run --locked pyright
uv run --locked pytest
```

For changes to retrieval or scoring, follow the [regression check](cli.md#check-for-regressions).
Inspect the questions behind each score change in the HTML comparison.
Check whether the relevant document moved down the ranking or disappeared
from the top results.

## Review the interactive report

After changing the report template or study data, build a local copy
from the saved measurements.

```bash
mkdir -p .retrieval-lab
retrieval-lab study demo .retrieval-lab/review.html
```

Open `.retrieval-lab/review.html` in a browser. Switch between the two test
collections, change the metric and move the latency slider. Check that the
recommended strategy fits the selected budget. Open a training sweep, then
return to a test collection and inspect the query rankings. Download a CSV
and compare its values with the displayed table.

When you finish, run `docker compose stop db` to stop the local service.
Compose keeps the database volume for the next session.

---

**Read more:** [Retrieval Lab](../README.md) · [Architecture](architecture.md) · [Experiments (4)](../experiments/README.md) · [CLI](cli.md)
