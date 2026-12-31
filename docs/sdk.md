# Python SDK reference

Import the SDK with `from retrieval_lab import sdk`. Follow the
[setup instructions](../README.md#setup) and run the examples from the
repository root with the virtual environment active. The [CLI](cli.md)
uses the same procedures and saved artifacts.

## Function index

Use `sdk.` before each function name. A `*` introduces keyword-only arguments.
The execution sections give the default directories and progress callback
behavior. The [result types](#result-shapes-and-checks) describe the fields
available on each configuration.

| Signature | Return type | Purpose |
| --- | --- | --- |
| [`load(path)`](#inspect-a-result-offline) | `list[Result]` | Read retrieval results from a JSON file. |
| [`load_artifact(path)`](#inspect-a-result-offline) | `AnyArtifact` | Read the full execution record, including its procedure and metadata. |
| [`run(experiment)`](#run-a-typed-experiment) | `list[Result]` | Evaluate a retrieval procedure and save each configuration to PostgreSQL. |
| [`execute(procedure, experiment=..., *, parent=None, parent_configuration=None, progress=...)`](#persist-an-execution-and-replay-it) | `Artifact` | Checkpoint retrieval results and publish one JSON artifact. |
| [`execute_index(procedure, experiment=..., *, parent=None)`](#benchmark-a-vector-index) | `IndexArtifact` | Benchmark synthetic vector indexes and publish the measurements. |
| [`pending()`](#resume-an-interrupted-execution) | `list[Checkpoint]` | List retrieval executions with saved work awaiting publication. |
| [`resume(identifier, *, progress=...)`](#resume-an-interrupted-execution) | `Artifact` | Continue a checkpoint by full execution ID. |
| [`compare(left, right, baseline_strategy=None, candidate_strategy=None)`](#compare-rankings) | `list[Difference]` | Measure aggregate changes for each strategy pair. |
| [`compare_queries(left, right, baseline_strategy=None, candidate_strategy=None)`](#compare-rankings) | `list[QueryDifference]` | Pair individual questions by ID and return their score changes. |
| [`check(baseline, candidate, thresholds=Thresholds())`](#result-shapes-and-checks) | `CheckResult` | Apply regression thresholds to every strategy. |
| [`diff(before, after)`](#change-one-parameter) | `dict[str, ParameterChange]` | Return changed procedure fields and their old and new values. |
| [`verify(original, replay, *, score_tolerance=1e-6, limit=10, metrics_only=False)`](#persist-an-execution-and-replay-it) | `Verification` | Check whether a replay reproduces a saved selection. |
| [`summarize(artifacts)`](#summarize-repeated-trials) | `ProcedureSummary` | Aggregate repeated executions of the same procedure. |
| [`summarize_configuration(selections)`](#summarize-repeated-trials) | `ConfigurationSummary` | Aggregate equivalent configurations across sweeps and standalone runs. |
| [`export(results, format="html", *, title=None, refs=None)`](#export-results) | `str` | Render one result or a sequence in the requested format. |

## Inspect a result offline

A **result** describes one retrieval configuration. An **artifact** records
the entire execution, including all sweep results, the procedure and its
metadata. A **selection** identifies the whole artifact or one configuration
within it.

| Reader | Accepted input | Returned data |
| --- | --- | --- |
| `sdk.load(path)` | A `str` or `Path` pointing to a report, comparison, sweep array or complete retrieval artifact | One item per configuration, even for a single run. |
| `sdk.load_artifact(path)` | A `Path` pointing to a versioned artifact | An `sdk.Artifact` for retrieval or an `sdk.IndexArtifact` for an index benchmark. |

`sdk.AnyArtifact` is the union of the two artifact types. Check the type
with `isinstance` before reading retrieval-specific fields. A missing file
raises `FileNotFoundError`. A schema validation failure in
`load_artifact` raises `ArtifactError` from `retrieval_lab.errors`.

The bundled baseline contains four strategies evaluated on five questions.
Reading saved results, comparing them and exporting reports work offline.

```python
from pathlib import Path

from retrieval_lab import sdk

path = Path("experiments/technical-support/results/baseline.json")
[example] = sdk.load(path)
record = sdk.load_artifact(path)
assert isinstance(record, sdk.Artifact)
print(record.ref, record.procedure.strategies)
print(sdk.export(example, "markdown", title="Equipment manuals"))
```

`sdk.load` raises `ValueError` for an index artifact or a published summary
that omits query details. Use `sdk.load_artifact` to inspect the saved
procedure and metadata. Replay a retrieval summary to regenerate rankings
before comparing individual queries.

### Compare rankings

`compare` and `compare_queries` each take two configuration results. They
pair shared strategies by default. If each side has one strategy, the
two strategies can differ. Select a specific pair by name when comparing
two strategies within the same result.

```python
from retrieval_lab import sdk

[example] = sdk.load("experiments/technical-support/results/baseline.json")
[change] = sdk.compare(example, example, baseline_strategy="bm25", candidate_strategy="rerank")
interval = change.confidence_95["recall"]
print(f"Recall change {change.delta.recall:+.3f} ({interval.low:+.3f} to {interval.high:+.3f})")

for row in sdk.compare_queries(example, example, "bm25", "rerank"):
    if row.delta.recall:
        print(row.before.question.id, row.before.metrics.recall, row.after.metrics.recall)
```

Deltas equal candidate minus baseline. Here `q5` accounts for the entire
Recall@2 gain of 0.20. The paired 95% interval spans 0.00 to 0.60 across
these five questions. Each query difference exposes `before`, `after` and
`delta`. Aggregate differences also include chunk counts and timing changes
when available.

Both sides must have the same corpus, labeled dataset, unique question IDs
and `top_k`. Incompatible inputs raise `ValueError`.

## Run a typed experiment

Start the [PostgreSQL service](getting-started.md#start-postgresql) for live runs.
Use `sdk.Procedure` for both execution methods. `sdk.Experiment` is an alias
for the same class. To reuse CLI settings, pass the JSON from
`retrieval-lab get procedure REF --json` to `sdk.Procedure.model_validate_json(data)`.

| Method | Base for relative input paths | What persists |
| --- | --- | --- |
| `sdk.run(experiment)` | Current working directory | PostgreSQL stores a report for each completed configuration. The caller receives the results in memory. |
| `sdk.execute(procedure, experiment)` | Experiment directory, defaulting to `Path("experiments/retrieval-strategies")` | PostgreSQL stores reports and checkpoints. The runner publishes one artifact under `results/<id>.json` in the experiment directory. |

The sweep below evaluates two BM25 chunk sizes on the same local manuals.
The order of `procedure.configurations()` matches the returned list.

```python
from retrieval_lab import sdk

procedure = sdk.Procedure(
    name="manuals",
    documents="experiments/technical-support/documents",
    dataset="experiments/technical-support/questions.jsonl",
    strategies=["bm25"],
    top_k=2,
    sweep={"chunk_size": [24, 48]},
)
before, after = sdk.run(procedure)
[change] = sdk.compare(before, after)
print(f"NDCG change {change.delta.ndcg:+.3f}")

limits = sdk.Thresholds(max_ndcg_drop=0.01)
verdict = sdk.check(before, after, limits)
print(verdict.passed, [(row.metric, row.status) for row in verdict.checks])
```

### Persist an execution and replay it

Pass the saved procedure unchanged to `execute` and set `parent` to the
original artifact. The replay receives its own ID. Both executions read
the same files relative to `root`.

```python
from pathlib import Path

from retrieval_lab import sdk
from retrieval_lab.artifact_store import Selection

root = Path("experiments/technical-support")
procedure = sdk.Procedure(dataset="questions.jsonl", documents="documents", top_k=2)
first = sdk.execute(procedure, root)
path = root / "results" / f"{first.id}.json"
saved = sdk.load_artifact(path)
assert isinstance(saved, sdk.Artifact)

replay = sdk.execute(saved.procedure, root, parent=saved)
replay_path = root / "results" / f"{replay.id}.json"
original_view = Selection(path, saved)
replay_view = Selection(replay_path, replay)
verification = sdk.verify(original_view, replay_view)
print(verification.passed, verification.changed_queries, verification.examples)
```

`verify` and `summarize_configuration` take `Selection` objects. Import
`Selection` directly from `retrieval_lab.artifact_store` as shown above.
`Selection(path, artifact)` selects all configurations.
Use `Selection(path, artifact, number=1)` for the first row of a sweep.
Selection numbers start at one. Python list indexes start at zero.

`verify` checks inputs, configuration, query order, metrics, rankings and
scores. `score_tolerance` sets the absolute score tolerance. `limit` caps
the number of examples returned. With `metrics_only=True`, verification
allows ranking drift while checking normalized inputs, configuration and
quality. Inspect `.passed` for the verdict, `.examples` for query differences and
`.timings` for latency changes. Timing and environment differences alone
do not fail verification.

### Change one parameter

This example continues from `saved` and `root` above. Validate the updated
procedure, then use `diff` to inspect the setting change and `compare` to
measure its effect. The parent and child must use the same input collection.

```python
updated = sdk.Procedure.model_validate(saved.procedure.model_dump() | {"chunk_size": 128})
variant = sdk.execute(updated, root, parent=saved)
print(sdk.diff(saved, variant))
[change] = sdk.compare(saved.result.runs[0], variant.result.runs[0])
print(change.delta.ndcg)
```

To replay one sweep row, pass `selection.procedure` as the first argument,
`parent=saved` and `parent_configuration=selection.number`. A configuration
outside the parent’s range raises `ValueError`.

### Summarize repeated trials

`summarize` takes a sequence of distinct retrieval artifacts with one
procedure ID. `summarize_configuration` takes a sequence of selections
with one configuration ID. Use the latter to group a sweep row with its
standalone replays. Both calls below use the same two trials from the
[replay example](#persist-an-execution-and-replay-it).

```python
trials = sdk.summarize([saved, replay])
settings = sdk.summarize_configuration([original_view, replay_view])
print(trials["trials"], trials["procedure_id"])
print(settings["configuration_id"], settings["refs"])
print(settings["runs"][0]["metrics"])
```

Each summary includes quality metrics and the median, minimum and maximum
of the trials’ P95 latencies per strategy. Empty inputs, repeated execution
IDs and incompatible environments or measurements raise `ValueError`.

### Resume an interrupted execution

`sdk.pending()` reads PostgreSQL checkpoints. Each checkpoint includes
`id`, `experiment`, `state`, `run_ids` and `total`. Pass the full `item.id`
from the chosen checkpoint to `sdk.resume(item.id)`.
The returned artifact keeps the checkpoint’s ID.

```python
from retrieval_lab import sdk

for item in sdk.pending():
    print(item.id, item.state, len(item.run_ids), item.total)
```

A `partial` checkpoint preserves completed configurations. Resume checks
the inputs, environment and thread settings before running the remaining
configurations. A `ready_to_publish` checkpoint already has every result,
so `resume` publishes the artifact immediately. If the first configuration
failed before committing, start the execution again.

`execute` and `resume` accept a `progress` callback with the signature
`(stage: str, completed: int, total: int) -> None`. Both default to silent
operation.

### Benchmark a vector index

`sdk.execute_index(sdk.IndexProcedure(rows=2000, queries=12))` runs a
synthetic nearest-neighbor benchmark. It returns an `IndexArtifact` with
measurements under `.result.measurements` and writes the artifact to the experiment’s
`results/` directory. The default experiment is `Path("experiments/vector-indexing")`.
Use `parent` to record a previous `IndexArtifact` as the source of a replay.
PostgreSQL needs pgvector for this benchmark.

## Result shapes and checks

| Type | Fields and behavior |
| --- | --- |
| `sdk.Result` | One configuration. A single strategy returns a `Report`. A `Comparison` groups several strategies in `.reports`. Both expose optional `.run` metadata. |
| `Report` | `.config` holds the settings, `.metrics` holds aggregate scores, `.queries` holds individual rankings and `.performance` holds optional timing measurements. |
| `sdk.Artifact` | `.procedure` describes the execution. `.result.runs` contains one result per configuration. `.metadata` records provenance. `.parent_id` and `.parent_configuration` identify the source of a replay. |
| `sdk.IndexArtifact` | `.procedure` is an `IndexProcedure` and `.result` is an `IndexResult`. |

Import `Report` and `Comparison` from `retrieval_lab.models` for type checks.
`sdk.ArtifactResult` wraps a list of configuration results in `.runs`.
Each result in `Report.queries` has a `.question`, ranked `.hits` and
per-question `.metrics`. A comparison contains one report per strategy.

`sdk.check` takes one configuration per side and requires the same strategies
in addition to the [comparison requirements](#compare-rankings). Incompatible
inputs raise `ValueError`. A threshold failure returns a verdict with
`passed=False` and individual decisions in `checks`.

By default, `sdk.Thresholds()` permits an absolute drop of 0.02 in each of
Recall, MRR and NDCG. Set `max_p95_ms` for an absolute latency budget or
`max_p95_increase_pct` for a relative one. Set `require_confidence=True`
to require the paired interval to exceed the quality budget before failing.
See [threshold behavior](cli.md#check-for-regressions).

### Export results

`sdk.export` takes a single result or a nonempty sequence. It returns text.
Pass one reference per configuration in `refs` to label CSV and HTML downloads.

| Format | Contents |
| --- | --- |
| `html` (default) | Interactive report with queries, labels and rankings |
| `json` | Complete retrieval results that `sdk.load` can read back |
| `csv`, `markdown` | Aggregate summaries by strategy and configuration |

The JSON export contains measurements. Keep the execution artifact to
preserve the procedure, metadata and replay history. This example writes
a report and reloads the exported results offline.

```python
from pathlib import Path

from retrieval_lab import sdk

runs = sdk.load("experiments/technical-support/results/baseline.json")
output = Path(".retrieval-lab")
output.mkdir(exist_ok=True)
(output / "manuals.html").write_text(sdk.export(runs), encoding="utf-8")
path = output / "manuals.json"
path.write_text(sdk.export(runs, "json"), encoding="utf-8")
restored = sdk.load(path)
print(len(restored))
```

## Inspect delivered evidence

`sdk.ContextEvaluator(documents, config)` reconstructs passages from the
original documents and a report’s configuration. Its first use may download
the pinned tokenizer. Call `score(hits, evidence, *, max_tokens=None)` to get
a `ContextScore` with the passages, token count, precision, recall and outcome.

`sdk.EvidenceSpan(start, end)` uses character offsets in the ingested
document. The end offset is exclusive. Each span covers a complete rationale, including any intervening
sentences. Multiple spans for one document are alternatives. Use the exact
documents and chunking configuration behind the saved hits.

```python
from pathlib import Path

from retrieval_lab import sdk
from retrieval_lab.ingestion import read_documents
from retrieval_lab.models import Comparison

[example] = sdk.load("experiments/technical-support/results/baseline.json")
assert isinstance(example, Comparison)
report = next(r for r in example.reports if r.strategy == "vector")
result = next(q for q in report.queries if q.question.id == "q5")
docs = read_documents(Path("experiments/technical-support/documents"))
doc = next(d for d in docs if d.id == "controllers/faults")
sentence = "The controller lost its sensor link."
start = doc.text.index(sentence)
labels = {doc.id: [sdk.EvidenceSpan(start, start + len(sentence))]}
evaluator = sdk.ContextEvaluator(docs, report.config)
context = evaluator.score(result.hits, labels, max_tokens=64)
print(context.outcome, context.precision, context.recall)
print([(p.document_id, p.text) for p in context.passages])
```

The first evaluation loads the pinned MiniLM tokenizer. Pass only the
ranked passages to a generator. Keep labels and evidence IDs for evaluation.
For an independently graded single-claim answer, call
`context.assess_answer(correct=True, citations={"controllers/faults"})`.
Missing evidence takes precedence. With complete evidence, an incorrect
answer is flagged separately from a correct answer with missing or
unmatched citations. A pass checks document IDs against delivered evidence.
Verifying entailment still requires reading the answer and its cited text.

---

**Read more:** [Retrieval Lab](../README.md) · [Architecture](architecture.md) · [Experiments (4)](../experiments/README.md) · [CLI](cli.md) · [Getting started](getting-started.md)
