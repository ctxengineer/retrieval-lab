import csv
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from bs4 import BeautifulSoup
from sqlalchemy import create_engine
from sqlalchemy.schema import CreateSchema, DropSchema
from typer.testing import CliRunner, Result

from retrieval_lab import manifest, sdk
from retrieval_lab.cli import app
from retrieval_lab.ingestion import read_documents
from retrieval_lab.models import Report
from retrieval_lab.storage import database_url

EXAMPLES = Path(__file__).resolve().parents[1] / "experiments" / "technical-support"
INGEST = ["ingest", str(EXAMPLES / "documents")]
BENCHMARK = ["benchmark", "--dataset", str(EXAMPLES / "questions.jsonl")]
runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RETRIEVAL_LAB_DATABASE_URL", "unavailable")


@pytest.fixture
def postgres_workspace(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    url = database_url("RETRIEVAL_LAB_TEST_POSTGRES_URL")
    # A separate schema lets CLI invocations use independent connections without touching user data.
    schema = f"lab_test_{uuid4().hex}"
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(CreateSchema(schema))
    try:
        test_url = url.update_query_dict({"options": f"-csearch_path={schema},public"})
        monkeypatch.setenv(
            "RETRIEVAL_LAB_DATABASE_URL", test_url.render_as_string(hide_password=False)
        )
        yield
    finally:
        with engine.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        engine.dispose()


def cli(*args: str, exit_code: int = 0) -> Result:
    result = runner.invoke(app, list(args), catch_exceptions=False)
    assert result.exit_code == exit_code, result.output
    return result


@pytest.mark.usefixtures("postgres_workspace")
def test_benchmark_workflow() -> None:
    cli(*INGEST)
    comparison = json.loads(
        cli(
            *BENCHMARK,
            "--strategies",
            "bm25,vector,hybrid,rerank",
            "--top-k",
            "2",
            "--candidate-count",
            "4",
            "--rerank-count",
            "3",
            "--rrf-k",
            "10",
            "--format",
            "json",
        ).stdout
    )
    bm25, vector, hybrid, rerank = comparison["reports"]
    assert [r["strategy"] for r in comparison["reports"]] == ["bm25", "vector", "hybrid", "rerank"]
    assert bm25["metrics"] == pytest.approx({"recall": 0.8, "mrr": 0.8, "ndcg": 0.77194374})
    assert bm25["queries"][0]["hits"][0]["document_id"] == "controllers/faults"
    # The paraphrase has no shared words with the relevant document.
    assert bm25["queries"][-1]["hits"] == []
    assert vector["queries"][-1]["hits"][0]["document_id"] == "controllers/faults"
    assert vector["performance"]["embeddings"]["encoded"] == 4
    assert json.loads(cli("report", "--format", "json").stdout) == comparison
    assert "Recall@2" in cli("report").stdout

    # Both sources agree on q1. Only vector search contributes to the fused score for q5.
    assert hybrid["queries"][0]["hits"][0]["score"] == pytest.approx(2 / 11)
    inspected = json.loads(cli("inspect", "--query", "q5", "--format", "json").stdout)
    assert inspected["hybrid"]["hits"][0]["score"] == pytest.approx(1 / 11)
    assert inspected["rerank"] == rerank["queries"][-1]
    assert (
        inspected["rerank"]["hits"][0]["vector_score"] == vector["queries"][-1]["hits"][0]["score"]
    )
    assert hybrid["queries"][0]["hits"][0]["bm25_score"] == bm25["queries"][0]["hits"][0]["score"]
    path = inspected["rerank"]["relevant_stages"]["controllers/faults"]
    assert path["bm25"]["status"] == "outside_pool" and path["vector"]["rank"] == 1
    assert path["fusion"]["rank"] == path["rerank"]["rank"] == path["final"]["rank"] == 1
    assert set(inspected["rerank"]["stage_ms"]) == {"bm25", "vector", "fusion", "rerank"}
    assert [hit["hybrid_rank"] for hit in inspected["rerank"]["hits"]] == [1, 3]

    rerun = json.loads(
        cli(*BENCHMARK, "--strategies", "vector", "--top-k", "2", "--format", "json").stdout
    )
    assert rerun["performance"]["embeddings"]["cached"] == 4
    assert rerun["metrics"] == vector["metrics"]
    compared = cli("compare", comparison["run"]["id"], rerun["run"]["id"], "--json")
    change = json.loads(compared.stdout)[0]
    assert change["warnings"] and change["candidate_cache"] == {"cached": 4, "encoded": 0}


@pytest.mark.usefixtures("postgres_workspace")
def test_chunked_retrieval(tmp_path: Path) -> None:
    # Both overlapping archive chunks outrank the two relevant documents.
    (tmp_path / "archive.md").write_text("alarm alarm alarm alarm alarm")
    (tmp_path / "display.md").write_text("alarm display alarm")
    (tmp_path / "manual.md").write_text("alarm troubleshooting guide")
    (tmp_path / "questions.jsonl").write_text(
        '{"id":"q","query":"alarm","relevance":{"display":1,"manual":2}}'
    )
    cli("ingest", ".")
    result = cli(
        "benchmark",
        "--dataset",
        "questions.jsonl",
        "--chunk-size",
        "3",
        "--overlap",
        "1",
        "--top-k",
        "2",
        "--format",
        "json",
    )
    report = json.loads(result.stdout)
    assert report["chunk_count"] == 4
    hits = report["queries"][0]["hits"]
    assert [hit["document_id"] for hit in hits] == ["archive", "display"]
    # Retrieved grades [0, 1] versus ideal [2, 1] at K=2.
    assert report["metrics"] == pytest.approx({"recall": 0.5, "mrr": 0.5, "ndcg": 0.23981247})


@pytest.mark.usefixtures("postgres_workspace")
def test_invalid_dataset(tmp_path: Path) -> None:
    cli(*INGEST)
    saved = json.loads(cli(*BENCHMARK, "--format", "json").stdout)
    (tmp_path / "bad.jsonl").write_text('{"id":"q","query":"x","relevance":{"missing":1}}')
    result = cli("benchmark", "--dataset", "bad.jsonl", "--format", "json", exit_code=1)
    assert result.stdout == ""
    assert "bad.jsonl:1: unknown document IDs: missing" in result.stderr
    assert json.loads(cli("report", "--format", "json").stdout) == saved


@pytest.mark.usefixtures("postgres_workspace")
def test_collection_replacement(tmp_path: Path) -> None:
    cli(*INGEST)
    saved = json.loads(cli(*BENCHMARK, "--format", "json").stdout)
    manual = tmp_path / "manual.html"
    manual.write_text("<script>hidden()</script>")
    assert "no searchable text" in cli("ingest", ".", exit_code=1).stderr
    assert json.loads(cli("report", "--format", "json").stdout) == saved

    manual.write_text("<h1>Gateway diagnostics</h1>")
    cli("ingest", ".")
    assert "No report" in cli("report", exit_code=1).stderr
    archived = cli("report", "--run", saved["run"]["id"], "--format", "json")
    assert json.loads(archived.stdout) == saved
    (tmp_path / "new.jsonl").write_text('{"id":"q","query":"gateway","relevance":{"manual":1}}')
    report = json.loads(cli("benchmark", "--dataset", "new.jsonl", "--format", "json").stdout)
    assert report["document_count"] == 1
    assert report["queries"][0]["hits"][0]["document_id"] == "manual"
    mismatch = cli("compare", saved["run"]["id"], report["run"]["id"], exit_code=1)
    assert "same corpus" in mismatch.stderr


@pytest.mark.usefixtures("postgres_workspace")
def test_empty_workspace() -> None:
    assert "retrieval-lab ingest" in cli(*BENCHMARK, exit_code=1).stderr
    assert "retrieval-lab run" in cli("report", exit_code=1).stderr


@pytest.mark.usefixtures("postgres_workspace")
def test_regression_check(tmp_path: Path) -> None:
    # One-word chunks split the matching phrase, so the archive wins a tie for q1.
    (tmp_path / "archive.md").write_text("alarm details")
    (tmp_path / "guide.md").write_text("alarm reset")
    (tmp_path / "notes.md").write_text("reset maintenance")
    (tmp_path / "questions.jsonl").write_text(
        '{"id":"q1","query":"alarm reset","relevance":{"guide":1}}\n'
        '{"id":"q2","query":"maintenance","relevance":{"notes":1}}\n'
    )
    cli("ingest", ".")
    run = ["benchmark", "--dataset", "questions.jsonl", "--top-k", "1", "--format", "json"]
    cli(*run, "-o", "baseline.json")
    cli(*run, "--chunk-size", "1", "-o", "candidate.json")
    check = ["check", "--baseline", "baseline.json", "--candidate", "candidate.json"]
    pair = ["compare", "baseline.json", "candidate.json", "--json"]
    lost = json.loads(cli(*pair, "--losses").stdout)
    assert lost["total"] == 1 and lost["items"][0]["query"] == "q1"
    assert cli(*pair, "--gains", "--count").stdout.strip() == "0"
    drop = json.loads(cli(*pair, "--largest-drops", "1").stdout)["items"][0]
    assert drop["delta"]["ndcg"] == -1
    detail = json.loads(cli(*pair, "--query", "q1").stdout)["items"][0]
    assert detail["baseline"]["relevant_ranks"] == {"guide": 1}
    assert detail["candidate"]["hits"][0]["document_id"] == "archive"
    failed = cli(*check, "--format", "markdown", "--html", "report.html", exit_code=1)
    assert "Retrieval check · FAIL" in failed.stdout
    assert "Recall@1 | 1.0000 | 0.5000 | -0.5000" in failed.stdout
    assert "Retrieval check · FAIL" in (tmp_path / "report.html").read_text()
    gated = json.loads(cli(*check, "--require-confidence", "--format", "json").stdout)
    assert gated["passed"]
    assert [r["status"] for r in gated["checks"]] == ["uncertain"] * 3 + ["advisory"]
    limits = ["--max-recall-drop", "0.5", "--max-mrr-drop", "0.5", "--max-ndcg-drop", "0.5"]
    assert "Retrieval check · PASS" in cli(*check, *limits).stdout
    ceiling = cli(*check, *limits, "--max-p95-ms", "0", "--json", exit_code=1)
    assert json.loads(ceiling.stdout)["checks"][-1]["status"] == "fail"
    assert "5000 ms" in cli(*check, *limits, "--max-p95-ms", "5000", "--format", "markdown").stdout


def test_offline_report_exports(tmp_path: Path) -> None:
    baseline = EXAMPLES / "results" / "baseline.json"
    result = json.loads(cli("report", str(baseline), "--format", "json").stdout)
    name = "=trial,</script><script>alert(1)</script>"
    result["run"]["name"] = name
    source = tmp_path / "run.json"
    source.write_text(json.dumps(result))
    report = ["report", "--run", str(source)]
    cli(*report, "--format", "html", "--title", "Trial", "-o", "report.html")
    page = BeautifulSoup((tmp_path / "report.html").read_text(), "html.parser")
    assert len(page.find_all("script")) == 2
    data = page.select_one("script#data")
    assert data and data.string
    payload = json.loads(data.string)
    assert json.loads(payload["json"]) == result
    assert payload["markdown"] == sdk.export(sdk.load(source), "markdown", title="Trial")
    assert "Recall@2" in payload["markdown"]
    rows = csv.DictReader(cli(*report, "--format", "csv").stdout.splitlines())
    for row, strategy in zip(rows, result["reports"], strict=True):
        assert row["ref"] == ""
        assert row["run_name"] == "'" + name
        assert float(row["recall"]) == strategy["metrics"]["recall"]
        assert row["git_commit"] == result["run"]["environment"]["git_commit"]
        assert row["code_sha256"] == result["run"]["environment"]["code_sha256"]
    cli(*report, "--format", "html", "-o", "run.json", exit_code=2)

    # A study archive can point to the same inode as its immutable run.
    saved = tmp_path / "saved.json"
    original = baseline.read_bytes()
    saved.write_bytes(original)
    alias = tmp_path / "trial.html"
    alias.hardlink_to(saved)
    for args in (
        ("study", "demo", str(alias)),
        (*report, "--format", "csv", "-o", str(alias)),
        ("check", str(source), str(saved), "--html", str(alias)),
    ):
        assert "Cannot overwrite" in cli(*args, exit_code=2).stderr
    assert saved.read_bytes() == original and saved.samefile(alias)


@pytest.mark.usefixtures("postgres_workspace")
def test_new_experiment() -> None:
    directory = Path("experiments/my-study")
    cli("init", str(directory))
    info = json.loads(cli("run", str(directory), "--json").stdout)
    output = Path(info["artifact"])
    assert output.parent == directory / "results"
    report = sdk.load(output)[0]
    assert isinstance(report, Report) and report.queries[0].hits[0].document_id == "controller"
    original = output.read_bytes()
    cli("init", str(directory), exit_code=1)
    cli("report", info["ref"], "--format", "json", "-o", str(output), exit_code=2)
    assert output.read_bytes() == original

    # The baseline keeps its directory source even when a JSONL corpus is added later.
    output.rename(directory / "results/baseline.json")
    alternate = directory / "documents.jsonl"
    alternate.write_text('{"id":"controller","text":"Alternate manual"}')
    for expected, options in (
        ("documents", ()),
        ("documents.jsonl", ("--documents", str(alternate))),
    ):
        args = [str(directory), *options, "--json"]
        manifest = json.loads(cli("validate", *args).stdout)["manifest"]
        assert manifest["documents"] == expected
        run = json.loads(cli("run", *args).stdout)
        assert manifest["corpus_sha256"] == run["fingerprints"]["corpus_sha256"]


@pytest.mark.usefixtures("postgres_workspace")
def test_sweep_and_paired_comparison(tmp_path: Path) -> None:
    (tmp_path / "manual.md").write_text("# Alpha\n\nOne two. Three four.\n\n# Beta\n\nAlarm.")
    (tmp_path / "queries.jsonl").write_text(
        '{"id":"q","query":"alarm","relevance":{"manual":1}}\n'
        '{"id":"q2","query":"beta","relevance":{"manual":1}}'
    )
    cli("ingest", ".")
    ready = json.loads(cli("run", "queries.jsonl", "--preflight", "--json").stdout)
    inputs = ready["checks"]["inputs"]
    assert (inputs["documents"], inputs["queries"]) == (1, 2)
    info = json.loads(
        cli(
            "run",
            "queries.jsonl",
            "--name",
            "split",
            "--query-limit",
            "1",
            "--hourly-usd",
            "3.6",
            "--sweep",
            "chunking=fixed,recursive,section",
            "--sweep",
            "chunk_size=4,10",
            "--json",
        ).stdout
    )
    results = json.loads(Path(info["artifact"]).read_bytes())["result"]["runs"]
    assert (
        len(list(csv.DictReader(sdk.export(sdk.load(info["artifact"]), "csv").splitlines()))) == 6
    )
    assert [r["chunk_count"] for r in results] == [2, 1, 3, 1, 3, 2]
    assert all(len(r["queries"]) == 1 for r in results)
    assert all(r["run"]["query_limit"] == 1 and r["run"]["sampling_seed"] == 42 for r in results)
    assert len({r["dataset_sha256"] for r in results}) == 1
    history = json.loads(cli("history", "--workspace", "--format", "json").stdout)["items"]
    assert [r["id"] for r in history] == [r["run"]["id"] for r in reversed(results)]
    assert cli("history", "--workspace", "--count").stdout.strip() == "6"
    page = json.loads(
        cli("history", "--workspace", "--offset", "1", "--limit", "2", "--json").stdout
    )
    assert page["total"] == 6 and page["items"] == history[1:3] and page["has_more"]
    assert history[0]["compute_usd"] == pytest.approx(history[0]["elapsed_s"] / 1000)
    assert history[0]["embedding_tokens"] == 0
    delta = json.loads(cli("compare", "split-001", history[0]["id"], "--format", "json").stdout)
    assert delta[0]["confidence_95"]["recall"] == {"low": 0, "high": 0}
    error = cli(
        "run", "queries.jsonl", "--chunk-size", "3", "--sweep", "overlap=0,3", "--json", exit_code=2
    )
    assert "overlap" in error.stderr
    assert json.loads(cli("history", "--workspace", "--format", "json").stdout)["items"] == history

    rows = json.loads(cli("snapshot", info["ref"], "--json").stdout)["runs"]
    assert rows == info["runs"] and len(rows) == 6
    assert rows[1]["config"] == {"chunking": "fixed", "chunk_size": 10}
    selected = json.loads(cli("get", "metrics", rows[1]["ref"], "--json").stdout)
    assert selected["runs"][0]["metrics"] == rows[1]["metrics"]
    exported = cli("report", info["artifact"], rows[1]["ref"], "--format", "csv")
    refs = [r["ref"] for r in csv.DictReader(exported.stdout.splitlines())]
    assert refs == [r["ref"] for r in rows] + [rows[1]["ref"]]
    first, second = info["ref"] + "#1", info["ref"] + "#2"
    delta = json.loads(cli("compare", first, info["ref"] + "#split-002", "--json").stdout)[0]
    assert delta["candidate"] == {"ref": second, "strategy": "bm25"}
    assert json.loads(cli("diff", first, second, "--json").stdout) == {
        "chunk_size": {"before": 4, "after": 10}
    }
    plan = json.loads(cli("get", "procedure", second, "--json").stdout)
    assert plan["sweep"] == {} and plan["chunk_size"] == 10
    child = json.loads(cli("replay", second, "--overlap", "1", "--json").stdout)
    assert child["parent_ref"] == second and child["configurations"] == 1
    assert json.loads(cli("lineage", child["ref"], "--json").stdout)[0]["ref"] == second
    cli("get", "metrics", info["ref"] + "#0", "--json", exit_code=1)

    seeded = cli("run", "queries.jsonl", "--query-limit", "1", "--sweep", "seed=1,2", "--json")
    row = json.loads(seeded.stdout)["runs"][1]["ref"]
    replayed = json.loads(cli("replay", row, "--json").stdout)
    fingerprint = json.loads(seeded.stdout)["runs"][1]["configuration_id"]
    assert replayed["configuration_id"] == fingerprint
    trials = json.loads(cli("summarize", "--configuration", fingerprint[:12], "--json").stdout)
    assert trials["trials"] == 2 and set(trials["refs"]) == {row, replayed["ref"]}
    paired = json.loads(cli("summarize", row, replayed["ref"], "--json").stdout)
    assert paired["runs"] == trials["runs"]
    cli("summarize", row, row, "--json", exit_code=1)
    run = json.loads(Path(replayed["artifact"]).read_bytes())["result"]["runs"][0]["run"]
    assert (run["sampling_seed"], run["config"]["seed"]) == (42, 2)
    assert (
        json.loads(cli("compare", row, replayed["ref"], "--json").stdout)[0]["delta"]["ndcg"] == 0
    )


@pytest.mark.usefixtures("postgres_workspace")
def test_budgeted_evidence_replay(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("alarm alarm alarm reset.\n\nAlarm reset procedure here.")
    (tmp_path / "questions.jsonl").write_text('{"id":"q","query":"alarm","relevance":{"guide":1}}')
    cli("ingest", ".")
    cli(
        "benchmark",
        "--dataset",
        "questions.jsonl",
        "--chunk-size",
        "4",
        "--format",
        "json",
        "-o",
        "ranking.json",
    )
    (report,) = sdk.load("ranking.json")
    assert isinstance(report, Report)
    assert report.metrics.recall == 1
    documents = read_documents(tmp_path)
    evaluator = sdk.ContextEvaluator(documents, report.config)
    hits = report.queries[0].hits
    text = documents[0].text
    evidence = {"guide": [sdk.EvidenceSpan(text.index("Alarm"), len(text))]}
    assert evaluator.score(hits, evidence).outcome == "incomplete_chunk"
    evidence["guide"].append(sdk.EvidenceSpan(0, text.index(".") + 1))
    clipped = evaluator.score(hits, evidence, max_tokens=4)
    assert clipped.tokens == 4 and clipped.outcome == "budget_loss"
    assert clipped.passages[0].text == "alarm alarm alarm reset"
    assert clipped.assess_answer(correct=False, citations=set()) == "budget_loss"
    full = evaluator.score(hits, evidence, max_tokens=5)
    assert full.outcome == "covered" and full.precision == full.recall == 1
    assert full.assess_answer(correct=False, citations={"guide"}) == "incorrect_answer"
    assert full.assess_answer(correct=True, citations={"other"}) == "citation_miss"
    assert full.assess_answer(correct=True, citations={"guide"}) == "passed"


@pytest.mark.usefixtures("postgres_workspace")
def test_agent_investigation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = "experiments/manuals"
    cli("init", directory)
    ready = json.loads(cli("run", directory, "--preflight", "--json").stdout)
    assert ready["ready"] and set(ready["checks"]) == {"postgresql", "inputs"}
    assert ready["checks"]["inputs"]["workload"]["timed_searches"] == 1
    public = json.loads(cli("run", "scifact", "--preflight", "--json").stdout)
    assert public["checks"]["scifact"]["status"] == "download"
    assert not Path(".retrieval-lab/scifact.zip").exists()
    plan = cli("run", directory, "--dry-run", "--json").stdout
    assert not list((Path(directory) / "results").iterdir())
    response = runner.invoke(
        app,
        ["run", "--procedure", "-", "--experiment", directory, "--json"],
        input=plan,
        catch_exceptions=False,
    )
    assert response.exit_code == 0, response.output
    assert not response.stderr
    first = json.loads(response.stdout)
    assert first["runs"][0]["metrics"]["bm25"]["ndcg"] == 1.0
    source = Path(first["artifact"])
    original = source.read_bytes()
    ref = first["ref"]
    assert json.loads(cli("get", "procedure", ref, "--json").stdout) == json.loads(plan)
    assert json.loads(cli("get", "artifact", ref, "--json").stdout) == json.loads(original)

    repeat = json.loads(cli("replay", ref, "--json").stdout)
    assert repeat["id"] != first["id"] and repeat["procedure_id"] == first["procedure_id"]
    candidate = json.loads(cli("replay", ref, "--chunk-size", "64", "--json").stdout)
    assert candidate["parent_id"] == first["id"]
    assert candidate["procedure_id"] != first["procedure_id"]
    other = candidate["ref"]
    (Path(directory) / "documents/controller.md").write_text("Changed corpus.")
    cli("inspect", ref, "--query", "q1", "--snippets", "--json", exit_code=1)
    changed = json.loads(cli("replay", ref, "--preflight", "--json", exit_code=1).stdout)
    assert not changed["ready"] and "inputs changed" in changed["checks"]["inputs"]["detail"]
    failed = cli("replay", ref, "--json", exit_code=1)
    assert not failed.stdout and "inputs changed" in json.loads(failed.stderr)["error"]["message"]

    monkeypatch.setenv("RETRIEVAL_LAB_DATABASE_URL", "unavailable")
    doctor = json.loads(cli("doctor", "--json", exit_code=1).stdout)
    assert not doctor["ready"] and {"embedding", "reranker", "scifact"} <= doctor["checks"].keys()
    assert "docker compose up --detach --wait db" in doctor["checks"]["postgresql"]["action"]
    verified = json.loads(cli("verify", ref, repeat["ref"], "--json").stdout)
    assert verified["passed"] and verified["evaluated"] == 1 and verified["raw_inputs_match"]
    for operation in ("verify", "check"):
        error = cli(operation, ref, str(source), "--json", exit_code=1)
        assert "distinct" in json.loads(error.stderr)["error"]["message"]
    drift = json.loads(Path(repeat["artifact"]).read_bytes())
    drift["result"]["runs"][0]["queries"][0]["hits"][0]["score"] += 0.1
    Path("drift.json").write_text(json.dumps(drift))
    scores = json.loads(cli("verify", ref, "drift.json", "--json", exit_code=1).stdout)
    assert scores["score_changes"] == 1 and scores["metric_changes"] == 0
    cli("verify", ref, "drift.json", "--metrics-only")
    mismatch = json.loads(cli("verify", ref, other, "--json", exit_code=1).stdout)
    assert not mismatch["configuration_match"] and not mismatch["passed"]
    history = json.loads(cli("history", "--limit", "2", "--json").stdout)
    assert (history["total"], history["returned"], history["has_more"]) == (3, 2, True)
    last = json.loads(cli("history", "--offset", "2", "--json").stdout)
    assert last["returned"] == 1 and not last["has_more"]
    assert cli("history", "--count").stdout.strip() == "3"
    assert json.loads(cli("diff", ref, other, "--json").stdout) == {
        "chunk_size": {"before": 256, "after": 64}
    }
    assert json.loads(cli("compare", ref, other, "--json").stdout)[0]["delta"]["recall"] == 0
    assert json.loads(cli("check", ref, other, "--json").stdout)["passed"]
    assert json.loads(cli("lineage", other, "--json").stdout)[0]["ref"] == ref
    assert (
        json.loads(cli("summarize", "--procedure", first["procedure_id"], "--json").stdout)[
            "trials"
        ]
        == 2
    )
    assert (
        json.loads(cli("inspect", ref, "--slowest", "1", "--json").stdout)["items"][0]["query"]
        == "q1"
    )
    cli("report", ref, other, "--format", "html", "-o", "pair.html")
    assert (tmp_path / "pair.html").is_file()
    assert source.read_bytes() == original

    # A published artifact can be renamed and reformatted without changing its identity.
    published = json.loads(original)
    published["procedure_id"] = published.pop("procedure_id")
    source.rename(source.with_name("baseline.json")).write_text(json.dumps(published, indent=2))
    source.with_name("manifest.json").write_text(
        json.dumps({"procedure_id": published["procedure_id"], "nested": {"id": published["id"]}})
    )
    # An unsupported record with the same ID must not shadow the current execution.
    outdated = source.with_name("outdated.json")
    outdated.write_text(json.dumps(published | {"schema_version": 1}))
    invalid = cli("get", "artifact", str(outdated), "--json", exit_code=1)
    assert json.loads(invalid.stderr)["error"]["code"] == "ARTIFACT_ERROR"
    filtered = cli("history", "--procedure", first["procedure_id"], "--json")
    assert {item["ref"] for item in json.loads(filtered.stdout)["items"]} == {ref, repeat["ref"]}
    cli(
        "report", ref, "--format", "json", "-o", str(source.with_name("baseline.json")), exit_code=2
    )
    assert json.loads(cli("get", "artifact", ref, "--json").stdout) == published


def test_published_experiments_and_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(EXAMPLES.parents[1])
    assert "hybrid" in json.loads(cli("list", "strategies", "--json").stdout)
    assert "rrf_k" in json.loads(cli("describe", "hybrid", "--json").stdout)["description"]
    assert "warm-up" in cli("describe", "p95-ms").stdout
    assert "…" not in cli("run", "--help").stdout
    baseline = sdk.load_artifact(EXAMPLES / "results/baseline.json").ref
    study = sdk.load_artifact(
        EXAMPLES.parent / "retrieval-strategies/results/strategy-comparison.json"
    ).ref
    metrics = json.loads(cli("get", "metrics", baseline, "--json").stdout)["runs"][0]["metrics"]
    assert metrics["bm25"]["p50_ms"] <= metrics["bm25"]["p95_ms"]
    assert metrics["bm25"]["confidence_95"]["mrr"]["high"] <= 1
    assert metrics["bm25"]["hit_at_1"] <= metrics["bm25"]["hit_at_k"] == 4
    assert json.loads(cli("get", "artifact", baseline, "--json").stdout) == json.loads(
        (EXAMPLES / "results/baseline.json").read_bytes()
    )
    same = ["compare", baseline]
    assert "--strategies" in cli(*same, baseline, "--json", exit_code=2).stderr
    pair = [*same, "--strategies", "bm25,vector", "--json"]
    assert json.loads(cli(*pair).stdout)[0]["candidate"]["strategy"] == "vector"
    assert json.loads(cli(*pair, "--queries", "--all").stdout)["returned"] == 5
    gain = json.loads(cli(*pair, "--largest-gains", "1").stdout)["items"][0]
    assert gain["delta"]["ndcg"] > 0
    question = json.loads(cli(*pair, "--query", "q5", "--snippets").stdout)["items"][0]
    assert "E104" in question["candidate"]["snippets"]["controllers/faults"]
    assert question["baseline"]["relevant_ranks"] == {}
    schema = json.loads(cli("schema", "procedure").stdout)
    assert schema["discriminator"]["propertyName"] == "command"
    recipe = tmp_path / "procedure.json"
    dry_run = ["run", "--procedure", str(recipe), "--dry-run", "--json"]
    for invalid in ("{}", '{"seed":42}', '{"dataset":"scifact"}'):
        recipe.write_text(invalid)
        assert "command" in cli(*dry_run, exit_code=2).stderr
    for raw, command in [
        ('{"command":"run","dataset":"scifact"}', "run"),
        ('{"command":"index"}', "index"),
    ]:
        recipe.write_text(raw)
        assert json.loads(cli(*dry_run).stdout)["command"] == command
    fields = schema["$defs"]["Procedure"]["properties"]
    sweep = fields["sweep"]
    assert not sweep["additionalProperties"]
    assert sweep["properties"]["chunk_size"]["items"] == {"type": "integer", "exclusiveMinimum": 0}
    assert "chunk-size" in json.loads(cli("list", "parameters", "--json").stdout)
    detail = json.loads(cli("describe", "chunk-size", "--json").stdout)
    assert (detail["default"], detail["unit"], detail["sweepable"]) == (256, "words", True)
    for key in ("chunk-size", "chunk_size"):
        plan = cli("run", "scifact", "--sweep", f"{key}=128,256", "--dry-run", "--json")
        assert json.loads(plan.stdout)["sweep"] == {"chunk_size": [128, 256]}
    # Every swept size is greater than the overlap, even though the unused default is not.
    plan = cli("run", "scifact", "--overlap", "300", "--sweep", "chunk-size=512,1024", "--dry-run")
    resolved = sdk.Procedure.model_validate_json(plan.stdout).configurations()
    assert [(c.chunk_size, c.overlap) for c in resolved] == [(512, 300), (1024, 300)]
    error = cli("run", "scifcat:train", "--dry-run", "--json", exit_code=2)
    assert "scifact:train" in json.loads(error.stderr)["error"]["message"]
    error = cli("run", "scifact", "--sweep", "chunk-siz=1,2", "--json", exit_code=2)
    assert "chunk_size" in json.loads(error.stderr)["error"]["message"]
    assert len(json.loads(cli("list", "experiments", "--json").stdout)) >= 3
    bad = cli(
        "run", "scifact", "--strategies", "rerank", "--candidate-count", "10", "--json", exit_code=2
    )
    assert not bad.stdout and json.loads(bad.stderr)["error"]["allowed_range"] == [5, 10]
    assert (
        json.loads(cli("get", "metrics", study, "--json").stdout)["runs"][0]["metrics"]["bm25"][
            "recall"
        ]
        > 0
    )
    assert json.loads(cli("replay", study, "--dry-run", "--json").stdout)["dataset"] == "scifact"
    data = json.loads(cli("get", "manifest", study, "--json").stdout)
    assert manifest.DatasetManifest.model_validate(data).selected_count == 300
    # More than sixteen published records guarantee a colliding one-digit prefix.
    refs = [r["ref"] for r in json.loads(cli("history", "--all", "--json").stdout)["items"]]
    prefix = next(ref[:2] for ref in refs if sum(r.startswith(ref[:2]) for r in refs) > 1)
    error = cli("get", "metrics", prefix, "--json", exit_code=1)
    assert "Ambiguous" in json.loads(error.stderr)["error"]["message"]
    assert (
        json.loads(cli("inspect", baseline, "--misses", "--json").stdout)["items"][0]["query"]
        == "q5"
    )


@pytest.mark.usefixtures("postgres_workspace")
def test_literal_dataset_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "experiments/titles"
    root.mkdir(parents=True)
    cli("init", str(root), "--jsonl")
    corpus, queries = root / "documents.jsonl", root / "questions.jsonl"
    record = {"id": "php", "text": "<?php display <script> & symbols"}
    query = {"id": "q", "query": "php", "relevance": {"php": 1}}
    assert {"id", "text"} == set(json.loads(cli("schema", "document").stdout)["required"])
    assert "relevance" in json.loads(cli("schema", "question").stdout)["required"]
    corpus.write_text(json.dumps(record) + '\n{"id":"p","text":"???"}\nbad JSON\n')
    queries.write_text(json.dumps(query) + '\n{"id":"x","query":"q","relevance":{"other":1}}')
    errors = json.loads(cli("validate", str(root), "--limit", "2", "--json", exit_code=1).stdout)
    assert errors["total"] == 3 and errors["has_more"] and len(errors["errors"]) == 2
    assert [e["line"] for e in errors["errors"]] == [2, 3]
    check = json.loads(cli("run", str(root), "--preflight", "--json", exit_code=1).stdout)
    assert check["checks"]["inputs"]["validation"]["total"] == 3
    failed = cli("run", str(root), "--json", exit_code=1)
    assert not failed.stdout and json.loads(failed.stderr)["error"]["code"] == "INVALID_DATASET"
    assert not list((root / "results").iterdir())
    corpus.write_text(json.dumps(record))
    queries.write_text(json.dumps(query))
    with monkeypatch.context() as patch:
        patch.setenv("RETRIEVAL_LAB_DATABASE_URL", "unavailable")
        assert json.loads(cli("validate", str(root), "--json").stdout)["valid"]
    source = {"preparation": "prepare.py", "sources": {"sample": "1" * 64}}
    (root / "provenance.json").write_text(json.dumps(source))
    run = json.loads(cli("run", str(root), "--json").stdout)
    doc = json.loads(cli("get", "document", run["ref"], "php", "--json").stdout)
    assert doc == record
    detail = json.loads(cli("inspect", run["ref"], "--query", "q", "--snippets", "--json").stdout)
    assert detail["bm25"]["snippets"]["php"] == record["text"]
    manifest = json.loads(cli("get", "manifest", run["ref"], "--json").stdout)
    assert manifest["kind"] == "jsonl"
    assert manifest["provenance"] == {**source, "license": None}
    assert run["fingerprints"]["corpus_sha256"] == manifest["corpus_sha256"]
    assert set(manifest["raw_sha256"]) == {"questions", "documents"}
    original = root / "originals"
    original.mkdir()
    (original / "php.md").write_text(record["text"])
    override = [str(root), "--documents", str(original), "--json"]
    assert json.loads(cli("validate", *override).stdout)["valid"]
    assert json.loads(cli("run", *override, "--dry-run").stdout)["documents"] == "originals"
    corpus.write_text(json.dumps(record) + "\n")
    assert "inputs changed" in cli("replay", run["ref"], "--json", exit_code=1).stderr
    assert run["runs"][0]["metrics"]["bm25"]["recall"] == 1
    cli("ingest", str(corpus))
    cli("run", str(queries), "--preflight")


@pytest.mark.usefixtures("postgres_workspace")
def test_resume_interrupted_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "experiments" / "recovery"
    cli("init", str(root))
    spec = sdk.Procedure(
        dataset="questions.jsonl", documents="documents", sweep={"chunk_size": [32, 64]}
    )

    def interrupt(stage: str, completed: int, total: int) -> None:
        if stage == "configuration" and completed == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        sdk.execute(spec, root, progress=interrupt)
    [item] = json.loads(cli("pending", "--json").stdout)
    assert (item["state"], item["completed"], item["total"]) == ("partial", 1, 2)
    first = json.loads(cli("report", "--format", "json").stdout)
    # Simulate an in-place source edit without changing the checkout or its Git status.
    package = shutil.copytree(Path(sdk.__file__).parent, tmp_path / "retrieval_lab")
    monkeypatch.setattr(manifest, "__file__", str(package / "manifest.py"))
    retriever = package / "retrieval.py"
    original = retriever.read_bytes()
    retriever.write_text("# different retriever")
    assert "code changed" in cli("resume", item["id"], exit_code=1).stderr
    assert json.loads(cli("pending", "--json").stdout) == [item]
    retriever.write_bytes(original)

    document = root / "documents/controller.md"
    original = document.read_bytes()
    document.write_text("Different text")
    failed = cli("resume", item["id"], "--json", exit_code=1)
    assert not failed.stdout and "inputs changed" in json.loads(failed.stderr)["error"]["message"]
    document.write_bytes(original)

    # A publication failure must leave the complete result recoverable without inputs.
    results = root / "results"
    results.rmdir()
    results.touch()
    failure = cli("resume", item["id"], exit_code=1)
    assert "configuration 2/2" in failure.stderr and item["id"] in failure.stderr
    assert json.loads(cli("pending", "--json").stdout)[0]["state"] == "ready_to_publish"
    results.unlink()
    document.unlink()
    published = json.loads(cli("resume", item["id"], "--json").stdout)
    assert published["id"] == item["id"] and Path(published["artifact"]).is_file()
    artifact = json.loads(cli("get", "artifact", published["ref"], "--json").stdout)
    assert Report.model_validate(artifact["result"]["runs"][0]) == Report.model_validate(first)
    assert json.loads(cli("history", "--workspace", "--json").stdout)["total"] == 2
    assert not json.loads(cli("pending", "--json").stdout)


@pytest.mark.usefixtures("postgres_workspace")
def test_resampling_preserves_workspace_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "documents.jsonl"
    questions = tmp_path / "questions.jsonl"
    corpus.write_text('{"id":"d","text":"alpha beta"}')
    questions.write_text(
        '{"id":"a","query":"alpha","relevance":{"d":1}}\n'
        '{"id":"b","query":"beta","relevance":{"d":1}}'
    )
    cli("ingest", str(corpus))
    start = cli("run", str(questions), "--experiment", str(tmp_path), "--json")
    original = json.loads(start.stdout)["artifact"]
    sampled = json.loads(cli("replay", original, "--query-limit", "1", "--json").stdout)
    assert sampled["queries"] == 1

    corpus.write_text('{"id":"d","text":"gamma"}')
    cli("ingest", str(corpus))
    check = cli("replay", original, "--query-limit", "1", "--preflight", "--json", exit_code=1)
    assert "inputs changed" in json.loads(check.stdout)["checks"]["inputs"]["detail"]
    assert "inputs changed" in cli("replay", original, "--query-limit", "1", exit_code=1).stderr

    # A report fingerprint alone cannot establish input identity.
    path = Path(sampled["artifact"])
    legacy = json.loads(path.read_bytes())
    del legacy["metadata"]["manifest"]
    copy = path.with_name("legacy.json")
    copy.write_text(json.dumps(legacy))
    assert "Invalid artifact" in cli("replay", str(copy), "--seed", "43", exit_code=1).stderr


def test_inconsistent_report_cannot_pass_regression_check() -> None:
    baseline = EXAMPLES / "results" / "baseline.json"
    artifact = json.loads(baseline.read_bytes())
    artifact["id"] = uuid4().hex
    candidate = artifact["result"]["runs"][0]
    candidate["run"]["id"] = uuid4().hex[:12]

    def rejected(reason: str) -> None:
        Path("candidate.json").write_text(json.dumps(artifact))
        for command in ("compare", "check", "verify", "summarize"):
            result = cli(command, str(baseline), "candidate.json", "--json", exit_code=1)
            assert reason in json.loads(result.stderr)["error"]["message"]

    report = candidate["reports"][0]
    samples = [q.pop("latency_ms") for q in report["queries"]]
    rejected("Invalid artifact")
    for row, sample in zip(report["queries"], samples, strict=True):
        row["latency_ms"] = sample
    query = report["queries"][0]
    stage = query["stage_ms"]["bm25"]
    query["stage_ms"]["bm25"] = 10_000
    rejected("stage bm25")
    query["stage_ms"]["bm25"] = stage
    # The same winning document with a changed grade leaves all three scores unchanged.
    labels = query["question"]["relevance"]
    query["question"]["relevance"] = {"controllers/faults": 1}
    rejected("dataset fingerprint")
    query["question"]["relevance"] = labels
    elapsed = query["latency_ms"]
    query["latency_ms"] = 10_000
    rejected("p95_ms")
    query["latency_ms"] = elapsed
    query["hits"] = []
    rejected("query q1 recall")
    query["metrics"] = {"recall": 0, "mrr": 0, "ndcg": 0}
    rejected("aggregate recall")


@pytest.mark.usefixtures("postgres_workspace")
def test_compare_snippets_uses_each_runs_sections(tmp_path: Path) -> None:
    # Both versions normalize to identical text. Only one starts a section at "Alarm".
    refs: list[str] = []
    for name, heading in (("original", "Alarm"), ("revised", "# Alarm")):
        root = tmp_path / name
        cli("init", str(root))
        (root / "documents/controller.md").write_text(f"# Manual\n\nIntro\n\n{heading}\n\nE104")
        run = cli("run", str(root), "--name", "manual", "--chunking", "section", "--json")
        refs.append(json.loads(run.stdout)["artifact"])
    summary = cli("summarize", *refs, "--json", exit_code=1)
    assert "section boundaries" in json.loads(summary.stderr)["error"]["message"]
    comparison = cli("compare", *refs, "--query", "q1", "--snippets", "--json")
    [row] = json.loads(comparison.stdout)["items"]
    assert row["baseline"]["snippets"]["controller"] == "Manual\nIntro\nAlarm\nE104"
    assert row["candidate"]["snippets"]["controller"] == "Alarm\nE104"
