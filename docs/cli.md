# Retrieval Lab CLI reference

```text
retrieval-lab COMMAND [ARGUMENTS] [OPTIONS]
retrieval-lab COMMAND --help
retrieval-lab GROUP SUBCOMMAND --help
```

Run examples from the repository root after [setup](../README.md#setup).
Activate the environment with `source .venv/bin/activate`. Shell examples
use Bash or Zsh and `jq` for JSON processing. In the syntax below, uppercase
names stand for values, brackets mark optional arguments and `...` indicates
repetition. Prefix each command in a table with `retrieval-lab`.

| Command group | Commands |
| --- | --- |
| [Discovery and inspection](#discover-and-inspect-offline) | `list`, `describe`, `schema`, `history`, `snapshot`, `get`, `inspect` |
| [Execution](#run-a-retrieval-experiment) | `doctor`, `run`, [`pending` and `resume`](#resume-an-interrupted-execution) |
| [Inputs](#bring-your-own-data) | `init`, `validate`, `ingest`, `datasets download` |
| [Configuration](#tune-a-benchmark) | Retrieval options and defaults |
| [Comparison](#run-a-sweep-and-compare-results) | `diff`, `compare`, [`check`](#check-for-regressions) |
| [Reproducibility](#verify-a-replay) | `replay`, `verify`, `lineage`, `summarize` |
| [Automation](#use-json-and-handle-errors) | JSON fields, pagination, stdout, stderr and exit codes |
| [Reports](#export-a-report) | `report` |
| [Other benchmarks](#other-benchmarks) | `index`, `study` |

## Discover and inspect offline

| Syntax | Accepted values |
| --- | --- |
| `list SUBJECT` | `datasets`, `strategies`, `metrics`, `experiments`, `parameters` |
| `describe NAME` | A strategy, metric or parameter name |
| `schema SUBJECT` | `procedure`, `result`, `artifact`, `manifest`, `provenance`, `document`, `question` |

Use `--json` on these commands for machine-readable output. The bundled
technical support baseline (`@04681629`) covers four strategies and five
questions at K = 2. These examples work offline.

```bash
retrieval-lab snapshot @04681629
retrieval-lab compare @04681629 --strategies bm25,vector --gains
retrieval-lab inspect @04681629 --query q5 --strategy vector --snippets
```

The comparison returns one gain. For `q5`, BM25 returned no hits and vector
search ranked `controllers/faults` first.

```bash
retrieval-lab run --help
retrieval-lab list strategies
retrieval-lab list metrics
retrieval-lab describe hybrid
retrieval-lab describe ndcg
retrieval-lab list parameters --json
retrieval-lab describe chunk-size --json
retrieval-lab schema procedure --json | jq '.["$defs"].Procedure.properties.sweep.properties | keys'
```

The schema example lists the fields accepted by `--sweep`.

### Find a saved run

`history [--experiment DIRECTORY] [--procedure PREFIX]` lists saved executions.
The procedure filter matches the beginning of a procedure ID.
`REF` accepts a path, an ID prefix starting with `@` or a reference with a
configuration selector.

```bash
retrieval-lab list experiments
retrieval-lab history --experiment experiments/technical-support --limit 5
retrieval-lab snapshot @ef6f59a8
retrieval-lab get procedure '@ef6f59a8#2'
```

- **`@04681629`** identifies one execution by a unique prefix of its ID. Use
  a longer prefix if the CLI reports an ambiguous match. An artifact path
  such as `experiments/technical-support/results/baseline.json` also works.
- **`@ef6f59a8#2`** selects the second configuration in a sweep. Copy the
  one-based reference from `snapshot`. A unique run name or run ID after
  `#` also resolves to the numbered row.
- **`--experiment DIRECTORY`** scopes a lookup to that directory’s `results/`.
  By default the CLI searches `experiments/*/results/` from the project root
  or `results/` when you work inside an experiment.

The published SciFact and NFCorpus artifacts omit per-query details. Their
settings, scores and timings are available offline. Replay a configuration
to regenerate its rankings before using `inspect` or paired comparisons.

### Read an artifact

`inspect REF [--strategy NAME] [--query ID] [--snippets]` returns saved rankings.
Use `--misses` to select questions with zero recall or `--slowest N` to rank by
latency. Select either one question with `--query ID` or a list with filters
and pagination. `--snippets` requires `--query` and access to the original text.

| Command | What it returns |
| --- | --- |
| `snapshot REF` | Scores, P50, P95 and the settings that vary across rows |
| `get summary REF` | IDs, path, input fingerprints and headline measurements |
| `get metrics REF` | Full row settings, quality intervals and hit counts when queries are present |
| `get timings REF` | Index time, model and embedding cache statistics, and search stages |
| `get procedure REF` | Reusable settings for the execution or selected row |
| `get manifest REF` | Input counts, hashes and available source provenance |
| `get environment REF` | Recorded platform, package versions and source revision when available |
| `get document REF DOC_ID` | Original document text from a matching local corpus |
| `get result REF` | Measurements and available query data for the selected scope |
| `get artifact REF` | The complete original record, even when the reference selects one row |

```bash
retrieval-lab inspect @04681629 --strategy bm25 --misses --limit 3
retrieval-lab inspect @04681629 --strategy rerank --slowest 2
retrieval-lab get document @04681629 controllers/faults
retrieval-lab get metrics @04681629 --json | jq '.runs[0].metrics.vector'
```

A saved ranking contains document IDs. `--snippets` and `get document` read
the original text and check its fingerprint. Supply `--documents PATH` if
the corpus moved, lives outside the experiment or came from the workspace.

## Run a retrieval experiment

```text
retrieval-lab run TARGET [OPTIONS]
retrieval-lab run --procedure FILE [--experiment DIRECTORY] [--json]
```

`TARGET` accepts an experiment directory, a questions file or a dataset
name. See [input sources](#choose-an-input-source) and [retrieval options](#tune-a-benchmark).
A successful retrieval execution saves one JSON artifact under
`results/<id>.json` in the experiment directory. The terminal prints the
reference and path. With `--json`, read `.ref` from the summary.

### Run BM25

The BM25 example requires PostgreSQL. The [replay example](#verify-a-replay)
uses `$base` from this block.

```bash
docker compose up --detach --wait db
retrieval-lab run experiments/technical-support --strategies bm25 --preflight
base=$(retrieval-lab run experiments/technical-support --strategies bm25 --json | jq -er .ref)
retrieval-lab snapshot "$base"
retrieval-lab inspect "$base" --query q2 --snippets
```

The bundled procedure sets `--top-k 2`. The expected BM25 scores are
0.80 Recall@2 and 0.7719 NDCG@2.

### Plan a run

| Command or option | Output |
| --- | --- |
| `doctor` | PostgreSQL connectivity, pgvector availability, dataset archives and model files |
| `validate DIRECTORY` | Offline checks for readable records, unique IDs and valid references |
| `run TARGET --dry-run --json` | Resolved procedure with defaults and sweep values |
| `run TARGET --preflight --json` | Resource readiness and estimated workload |

Use `--dry-run` and `--preflight` separately. Both also work on `replay` and
`index`. Preflight leaves the database and caches unchanged. A `download`
status means execution needs network access. A blocking error sets `ready`
to false. When retrieval inputs are available, `.checks.inputs.workload`
counts configurations, timed searches, warm-ups and the upper bound on
reranker pairs.

### Save or pipe a procedure

A JSON procedure needs an explicit `command` of `run` or `index`. This example changes the fusion
constant and validates the edited procedure without running a search.

```bash
retrieval-lab run scifact:train --strategies hybrid --query-limit 20 --dry-run --json \
  | jq '.rrf_k = 10' \
  | retrieval-lab run --procedure - --dry-run --json
```

Remove the final `--dry-run` to execute. Use `--procedure FILE` for saved
JSON. Supply the complete procedure on its own, without a dataset argument
or tuning flags. Relative input paths in JSON resolve from the experiment
directory. Use `--experiment DIRECTORY` to set that base explicitly.
Use `--procedure -` to read JSON from stdin.

### Resume an interrupted execution

`retrieval-lab pending --json` lists retrieval executions with at least one
committed configuration awaiting publication. Each entry contains `id`,
`experiment`, `name`, `state`, `completed` and `total`.

```text
retrieval-lab pending [--json]
retrieval-lab resume ID [--json] [--quiet]
```

Pass the full `id` from `pending` to `resume`. A successful `resume` returns
the same summary as `run`.

| State | Behavior |
| --- | --- |
| `partial` | Check the Python source fingerprint, execution environment, thread settings and input manifest, then run the remaining configurations. |
| `ready_to_publish` | Publish the saved results without repeating any searches. |

If the code, inputs or environment changed, restore them or start a new run.
Restart sweeps that lack a source fingerprint or failed before the first checkpoint.

## Run a sweep and compare results

```text
retrieval-lab run TARGET --sweep FIELD=VALUE,VALUE [--sweep FIELD=VALUE,VALUE ...]
retrieval-lab diff BASELINE CANDIDATE
retrieval-lab compare BASELINE CANDIDATE [OPTIONS]
retrieval-lab compare REF --strategies FIRST,SECOND [OPTIONS]
```

Supply each field once. The runner evaluates the Cartesian product of the
values on a shared sample and saves all configurations in one artifact.
The following example defines `$sweep`, `$fixed` and `$section` for later
commands. Use `snapshot` to check the row numbers before selecting a pair.

```bash
sweep=$(retrieval-lab run experiments/technical-support --strategies bm25 \
  --sweep chunking=fixed,section --sweep chunk-size=24,48 --json | jq -er .ref)
retrieval-lab snapshot "$sweep"

fixed="${sweep}#1"
section="${sweep}#3"
retrieval-lab diff "$fixed" "$section"
retrieval-lab compare "$fixed" "$section"
retrieval-lab compare "$fixed" "$section" --improved
retrieval-lab compare "$fixed" "$section" --query q2 --snippets
```

`diff` returns the procedure fields that changed. `compare` reports
**candidate minus baseline**. In this example, both configurations use
24-word chunks. Switching from fixed to section boundaries raises mean
NDCG@2 from 0.7719 to 0.8000 while Recall@2 stays at 0.80.

| Query selection | Filter |
| --- | --- |
| A first hit or the loss of the last hit | `--gains` or `--losses` |
| Any increase or decrease in NDCG | `--improved` or `--regressed` |
| The biggest NDCG changes in one direction | `--largest-gains 5` or `--largest-drops 5` |
| Per-query scores and relevant ranks | `--queries` |
| Both rankings for one question | `--query q2`, optionally with `--snippets` |

A gain requires a change from zero hits to at least one. An improvement
only requires higher NDCG. For new runs, `inspect REF --query ID --json`
includes `relevant_stages` per strategy. The value `outside_pool` means
that stage’s candidate list omitted the target.

Two runs must share a corpus, labeled sample, query IDs and cutoff.
The CLI pairs common strategies by default. Use `--strategies bm25,vector`
to compare two strategies in one run, or `--baseline-strategy` and
`--candidate-strategy` to choose the two sides explicitly.

## Verify a replay

```text
retrieval-lab replay REF [OPTIONS]
retrieval-lab verify ORIGINAL REPLAY [--score-tolerance FLOAT] [--metrics-only]
retrieval-lab summarize REF [REF ...]
retrieval-lab summarize --procedure PREFIX
retrieval-lab summarize --configuration PREFIX
retrieval-lab lineage REF
```

`replay` records the original artifact as the parent of a new execution.
`lineage REF` lists the execution and its ancestors.
This example uses `$base` from [Run BM25](#run-bm25).

```bash
repeat_ref=$(retrieval-lab replay "$base" --json | jq -er .ref)
retrieval-lab verify "$base" "$repeat_ref" --json
retrieval-lab summarize "$base" "$repeat_ref"
```

`verify` requires distinct executions and checks the procedure, input hashes, query order, quality,
top-K membership, rank order, source ranks and scores. The default absolute
score tolerance is `1e-6`. Use `--score-tolerance 0` for exact scores or
`--metrics-only` to allow ranking drift while checking normalized inputs,
configurations and quality. Environment and latency differences are reported
separately. Inspect `passed` and `examples` when verification fails.

`summarize` reports the median and range of per-trial P95s. It requires
compatible environments, models, section boundaries for section chunking and validated measurements. Repetitions measure
timing variation without adding new labeled questions.

### Change one setting

Use `$section` from the [sweep](#run-a-sweep-and-compare-results) to replay
just the 24-word section configuration with a larger window.

```bash
variant=$(retrieval-lab replay "$section" --chunk-size 64 --json | jq -er .ref)
retrieval-lab lineage "$variant" --json | jq 'map(.ref)'
retrieval-lab diff "$section" "$variant"
retrieval-lab compare "$section" "$variant" --largest-drops 3
```

Replaying a row preserves the sample unless you change the sampling
settings. Replaying a whole sweep with `--chunk-size 64` fixes the size at
64 and keeps the other dimensions. New `--sweep` flags replace the entire
grid. Start a new `run` when the corpus or labels change.

To find repeated trials, pass the `procedure_id` from `get summary` to
`history --procedure` or `summarize --procedure`. Use
`summarize --configuration` with a row’s `configuration_id` from
`snapshot --json` to include that row and its standalone replays.

## Bring your own data

| Syntax | Effect |
| --- | --- |
| `init DIRECTORY [--jsonl]` | Write starter files in a new or empty directory. The default corpus uses Markdown. |
| `validate TARGET [--documents PATH] [--limit N] [--json]` | Check a directory or questions file offline. The limit bounds the issues shown. |
| `ingest PATH` | Replace the active PostgreSQL collection with documents from a directory or JSONL file. |
| `datasets download NAME` | Download and verify a built-in dataset archive for later runs. |

```bash
retrieval-lab init experiments/my-search --jsonl
retrieval-lab validate experiments/my-search --limit 5 --json
retrieval-lab schema document
retrieval-lab schema question
```

Replace the starter data with one UTF-8 JSON object per line. A minimal
`documents.jsonl` record has an explicit string ID and literal text.

```json
{"id":"manual-42","text":"E104 means the controller lost contact with its sensor."}
```

A `questions.jsonl` record connects a query to one or more document IDs.

```json
{"id":"q1","query":"probe disconnected","relevance":{"manual-42":2},"tags":["paraphrase"]}
```

Give every document and every question a unique ID within its file.
Relevance grades are nonnegative integers with at least one positive
grade per question. Unjudged documents score zero. Tags are optional.

Validate again after editing. The report gives the total issue count and
a bounded list of locations, reasons and suggested corrections. Once the
data passes, start PostgreSQL and run the benchmark.

```bash
retrieval-lab validate experiments/my-search && retrieval-lab run experiments/my-search
```

### Choose an input source

| Source | How the CLI finds documents |
| --- | --- |
| Experiment directory | `run DIRECTORY` reads `questions.jsonl` and prefers `documents.jsonl` over `documents/`. A saved `results/baseline.json` supplies procedure defaults when present. |
| Separate files | `run PATH/questions.jsonl --documents PATH/documents.jsonl --experiment PATH` reads those inputs and saves results under `PATH/results/`. A document directory also works. |
| PostgreSQL workspace | `ingest PATH` **replaces the active collection**. Use `run PATH/questions.jsonl` without `--documents` to search it. Directory experiments need no ingestion step. |
| Built-in collection | `run scifact:train` supplies documents and judgments together. Use `list datasets` to see available splits. Omitting the split selects the test set. |

Omit `--jsonl` from `init` to start with Markdown. Directory readers also
accept HTML and PDFs with extractable text. They skip hidden paths and
symlinks. A file’s relative path without its last extension becomes its ID,
so `documents/controllers/faults.md` maps to `controllers/faults`.

For a public dataset, put download URLs, SHA-256 values, preparation
instructions and an optional license in `provenance.json`. Run
`schema provenance` for the format. The CLI records this information
alongside input hashes and never executes the preparation instructions.

## Tune a benchmark

Use `list datasets` to discover valid collection names and splits.
`--preflight` resolves the resource requirements for the selected split.

```bash
retrieval-lab list datasets --json
retrieval-lab run scifact:train --strategies hybrid --query-limit 20 --preflight
```

The first live run downloads and verifies the dataset archive. To populate
the cache ahead of time, use `retrieval-lab datasets download scifact` or
`retrieval-lab datasets download nfcorpus`. Vector and hybrid runs also need
the embedding model. Reranking adds a cross-encoder.

These defaults apply to a new retrieval procedure. Use `--dry-run` to see
the actual values inherited from a baseline or replay.

| Option | Default | What changes |
| --- | --- | --- |
| `--strategies` | `bm25` | Comma-separated `bm25`, `vector`, `hybrid`, `rerank` |
| `--top-k` | 5 | Number of distinct ranked documents evaluated per query |
| `--query-limit` | All | Size of the deterministic sample shared across a sweep |
| `--chunking` | `fixed` | Use `recursive` or `section` to change boundary rules |
| `--chunk-size`, `--overlap` | 256, 0 | Maximum words and shared words per chunk. Overlap must be smaller than size. |
| `--bm25-k1`, `--bm25-b` | 1.5, 0.75 | Term frequency saturation and document length normalization |
| `--candidate-count` | 50 | Documents per source for fusion. Must be at least K for hybrid or rerank. |
| `--rrf-k` | 60 | Reciprocal rank fusion constant. Each source contributes `1 / (rrf_k + rank)`. |
| `--rerank-count` | 30 | Number of fused candidates to rescore. Must lie between K and candidate count. |
| `--seed`, `--bootstrap-samples` | 42, 2,000 | Sampling seed and number of resamples for quality intervals |

`--hourly-usd` prices elapsed compute time. `--embedding-usd-per-million`
prices newly encoded chunk tokens and query tokens, including warm-ups.
Both are estimates. Look at the cache counts and warnings in `compare`
before attributing lower indexing time or token cost to a setting change.

## Use JSON and handle errors

With `--json`, `run`, `replay` and `resume` suppress progress and write a
compact summary to stdout on success. An execution error produces a single
JSON object on stderr. In terminal mode, `--quiet` suppresses Retrieval
Lab’s progress messages. Use `set -o pipefail` in scripts so the shell
notices an upstream failure.

The first pipeline uses `$sweep` from [the sweep example](#run-a-sweep-and-compare-results).

```bash
retrieval-lab snapshot "$sweep" --json \
  | jq -r '.runs[] | [.ref, .metrics.bm25.ndcg, .metrics.bm25.p95_ms] | @tsv'

retrieval-lab inspect @04681629 --strategy bm25 --all --json \
  | jq '.items[] | select(.metrics.recall == 0) | {query, tags}'
```

| Output | Fields to read |
| --- | --- |
| Retrieval run, snapshot or metrics | `.runs[]` even for one configuration. Each row carries `.ref`, `.configuration_id` and `.metrics` keyed by strategy. |
| History, query lists and filtered comparisons | `.items[]`, `.total`, `.returned`, `.offset`, `.limit`, `.has_more` |
| `inspect --query` | One object keyed by strategy, such as `.vector.hits[0].document_id` |
| Aggregate `compare` | An array of paired changes, such as `.[0].delta.ndcg` and `.[0].confidence_95.ndcg` |
| `get artifact` | The execution’s `.id`, `.procedure`, `.result` and `.metadata` |

Page lists with `--limit` and `--offset`. Use `--count` alone for a number
or `--all` alone for all matching rows. An unfiltered query list contains
one row per question and strategy. Filter by strategy before counting misses.

### Exit codes and diagnostics

| Status | Meaning | Where to read the result |
| --- | --- | --- |
| `0` | Command succeeded | stdout or the requested output file |
| `1` | An assessment failed or execution encountered an error | Assessment report on stdout for `validate`, `--preflight`, `verify` and `check`. Execution errors go to stderr. |
| `2` | Invalid arguments or configuration | Diagnostic on stderr |

An invalid configuration exits with status 2. For example, requesting 30
reranked documents from 10 candidates at K = 5 produces this error on
stderr with `--json`.

```json
{"error":{"code":"INVALID_CONFIGURATION","message":"rerank_count=30 must be between 5 and 10","field":"rerank_count","value":30,"allowed_range":[5,10]}}
```

With `--json`, read `.error.code` and `.error.message` on stderr.
Configuration errors may include the offending field, value and allowed
range. For an interrupted sweep, see [resume an interrupted execution](#resume-an-interrupted-execution).

## Check for regressions

```text
retrieval-lab check BASELINE CANDIDATE [OPTIONS]
retrieval-lab check --baseline REF --candidate REF [OPTIONS]
```

`check` returns status 1 if any strategy fails. The example reruns all
four strategies and writes an HTML report even on a measured regression.

```bash
candidate=$(retrieval-lab run experiments/technical-support --json | jq -er .ref)
retrieval-lab check @04681629 "$candidate" --format markdown \
  --html experiments/technical-support/results/check.html
```

Both sides need the same strategy set, corpus, questions and cutoff.
The command requires distinct run IDs and checks every strategy independently.

- **Quality.** An absolute drop greater than 0.02 in Recall, MRR or NDCG
  fails by default. Set `--max-recall-drop`, `--max-mrr-drop` and
  `--max-ndcg-drop` separately. A drop of 0.02 is two percentage points.
- **Confidence.** With `--require-confidence`, a quality drop fails only
  when the entire paired 95% interval exceeds the allowed loss. A drop
  beyond budget with an interval crossing the boundary is `uncertain`
  and passes.
- **Latency.** P95 is advisory by default. `--max-p95-ms 50` sets an
  absolute ceiling and `--max-p95-increase-pct 10` allows a 10% increase.
  When you supply both, the candidate must meet both.

## Export a report

`retrieval-lab report REF [REF ...] --format FORMAT [--output FILE]`
accepts `terminal` (default), `html`, `markdown`, `csv` and `json`.
Choose a file format when specifying `--output`. HTML comparisons require
the same corpus, queries and cutoff across inputs.

Use the references from the [chunking sweep](#run-a-sweep-and-compare-results).

```bash
retrieval-lab report "$fixed" "$section" --format html \
  --output experiments/technical-support/results/chunking.html
retrieval-lab report "$sweep" --format csv
```

HTML provides an interactive comparison. CSV contains aggregate rows with
references you can reuse locally. Markdown works for a review, and JSON
exports the selected benchmark results. To preserve the procedure and
metadata too, keep the original artifact. Review query text, relevance
labels, document IDs and environment details before sharing.

Retrieval runs without a chosen directory default to
`experiments/retrieval-strategies/results/`. Synthetic `index` runs default
to `experiments/vector-indexing/results/`. Git ignores new result files
unless explicitly included. Older workspace records remain available via
`history --workspace` and `report --run NAME`.

## Other benchmarks

### Vector indexes

| Syntax | Behavior |
| --- | --- |
| `index [--rows N] [--queries N] [--clients N] [--seed N] [--skip-hnsw]` | Compare exact, IVFFlat and HNSW search on synthetic vectors. Defaults to 100,000 rows, 100 queries, four clients and seed 42. |

```bash
retrieval-lab index --rows 2000 --queries 12
```

Use `snapshot REF` to read index throughput, latency and neighbor recall.
See the [index protocol](../experiments/vector-indexing/README.md#index-protocol)
for measurement details.

### Study commands

| Syntax | Behavior |
| --- | --- |
| `study run DIRECTORY [--resume] [--include-depths]` | Run the training sweeps and repeated test trials. Use `--resume` to reuse completed trials in the directory. |
| `study quality STUDY DIRECTORY [--replay]` | Check `strategy-comparison` or `nfcorpus` against frozen scores. With `--replay`, read the first saved trial. |
| `study analyze DIRECTORY` | Summarize completed trials offline. |
| `study diagnose DIRECTORY [--include-depths]` | Analyze first-trial rankings against the source corpora. |
| `study evidence DIRECTORY [--include-depths]` | Evaluate evidence coverage for saved SciFact rankings. |
| `study demo OUTPUT` | Build the offline HTML demo from bundled measurements and rankings. |

---

**Read more:** [Retrieval Lab](../README.md) · [Architecture](architecture.md) · [Experiments (4)](../experiments/README.md) · [Getting started](getting-started.md)
