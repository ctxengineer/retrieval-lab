# Retrieval Lab Architecture

[Retrieval Lab](../README.md) is a local Python application for comparing how
retrieval strategies rank documents. It runs the same labeled questions against
each strategy and records both the rankings and the time it took to produce them.

## Core concepts

| Concept                | Description                                                                                                                                  |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Experiment**         | A directory grouping measurements for one research question.                                                                                 |
| **Procedure**          | A validated specification including resolved parameters, data sources, strategies and sweep dimensions.                                      |
| **Artifact**           | A versioned JSON file with an execution ID, procedure, results, provenance and optional parent ID.                                           |
| **Corpus**             | The collection of documents being searched.                                                                                                  |
| **Evaluation dataset** | A collection of queries and relevance judgments that identify which documents are relevant to each query.                                    |
| **Sweep**              | A series of runs that systematically vary one or more configuration parameters to measure their impact on retrieval quality and performance. |
| **Retrieval strategy** | The approach used to retrieve and rank documents, such as BM25, vector search or hybrid search.                                              |
| **Evaluation metrics** | The measurements used to assess retrieval quality and performance, including Recall, MRR, NDCG and latency.                                  |
| **Run**                | A single execution of an experiment using one configuration and one or more retrieval strategies.                                            |
| **Report**             | The rankings, metrics, timings and metadata recorded for a retrieval strategy during a run.                                                  |

## CLI and Python SDK

- **CLI** — Run existing experiments from the terminal.
- **SDK** — Build, customize and automate experiments from Python.

```text
       CLI                  Python SDK
        │                       │
        └───────────┬───────────┘
                    │
          Experiment Engine
                    │
        ┌───────────┼───────────┐
        │           │           │
    Retrieval   Evaluation   Storage
```

### 1. CLI — Replaying a baseline

Replay the technical support baseline to compare four retrieval strategies
on the local manuals. The new artifact records the baseline as its parent.

```bash
retrieval-lab replay experiments/technical-support/results/baseline.json
```

### 2. SDK — Replaying a baseline in Python

```python
from pathlib import Path

from retrieval_lab import sdk

root = Path("experiments/technical-support")
baseline = sdk.load_artifact(root / "results" / "baseline.json")
assert isinstance(baseline, sdk.Artifact)
candidate = sdk.execute(baseline.procedure, root, parent=baseline)
print(candidate.ref)
```

### What each interface supports

| Use case                               | CLI | SDK |
| -------------------------------------- | :-: | :-: |
| Run predefined experiments             | ✅  | ✅  |
| Compare retrieval strategies           | ✅  | ✅  |
| Generate reports                       | ✅  | ✅  |
| Check for regressions                  | ✅  | ✅  |
| Integrate into Python applications     |     | ✅  |
| Perform custom analysis in Jupyter     |     | ✅  |
| Programmatically construct experiments | ✅  | ✅  |
| Build custom evaluation pipelines      |     | ✅  |

## Experiment lifecycle

A **configuration** fixes settings such as passage length and the number of
documents to return. A **sweep** varies those settings across several runs.
Each run can compare multiple retrieval strategies.

1. The runner expands the sweep and validates every configuration before indexing.
2. It loads the documents and labeled questions once. If the experiment requests
   a sample, the runner selects it once using the configured seed.
3. For each configuration, the evaluator splits documents into passages and
   builds each required index once. Strategies share the indexes and run their
   own searches.
4. For each configuration, the runner saves the report and a recovery
   checkpoint in a single PostgreSQL transaction.
5. Once every configuration completes, the runner publishes one immutable
   artifact under `results/<id>.json`. It flushes a temporary file and
   creates a hard link in the same directory so readers see a complete
   file and an existing ID cannot be replaced.

If a configuration fails, earlier runs and any embeddings already cached
remain available. Once at least one configuration has completed, use
`retrieval-lab pending` to find the execution ID and `retrieval-lab resume <id>`
to continue from the last checkpoint. Before running the remaining
configurations, Retrieval Lab checks that the inputs and execution
environment still match.

## Document ingestion and indexing

An experiment can read local files, reuse the active collection in PostgreSQL
or load a public dataset such as SciFact or NFCorpus. For local files, the path
relative to the document directory supplies the ID. For example, the
technical support benchmark labels `controllers/faults` as relevant to
the query `E104` because the answer appears in `controllers/faults.md`.

The chunker splits documents into fixed word windows, passages that follow
text boundaries or sections. BM25 indexes the passage terms in memory. Vector
search encodes passages and uses pgvector to find nearby embeddings.

Both methods keep the best passage from each document before applying the
result limit. A long manual can therefore occupy only one position in the
ranking, even when several passages match.

## Retrieval strategies

The pipeline supports four strategies. Each returns ranked document IDs and
the passage selected for each document.

| Strategy              | How it ranks documents                                                             |
| --------------------- | ---------------------------------------------------------------------------------- |
| BM25                  | Scores matching query terms using term frequency, rarity and passage length.       |
| Vector                | Orders passages by exact cosine distance from the query embedding.                 |
| Hybrid                | Uses reciprocal rank fusion to combine positions in the BM25 and vector lists.     |
| Hybrid with reranking | Uses a cross-encoder to score the query together with each leading hybrid passage. |

For hybrid search, `candidate_count` controls how many documents each source
contributes. `rerank_count` limits how many fused candidates the cross-encoder
sees. Finally, `top_k` sets how many documents reach the evaluator.

## Evaluation and benchmarking

The evaluator passes only the query text to the pipeline. Once the ranking
returns, it uses the question’s relevance labels to compute three metrics at
the configured cutoff.

- **Recall** measures the fraction of relevant documents retrieved.
- **Mean reciprocal rank (MRR)** rewards finding the first relevant document early.
- **Normalized discounted cumulative gain (NDCG)** rewards placing more relevant
  documents higher when labels distinguish degrees of relevance.

Each strategy gets one untimed warm-up search. The evaluator then runs queries
sequentially, records time per stage and reports median and 95th percentile
search latency. Index construction time is recorded separately. The report
includes bootstrap confidence intervals for the average quality scores.

## Data storage and caching

The artifact store resolves
`@prefix` against local JSON files. Ambiguous prefixes fail. Replays get
a new ID and record the parent ID. The procedure fingerprint hashes
canonical JSON with resolved defaults. Two executions can share a
procedure even when the host or input files changed. Input fingerprints
and environment metadata support separate compatibility checks.

A PostgreSQL workspace holds one active document collection, a history of
completed runs and a persistent embedding cache. Replacing the collection
clears the current report selection while preserving history and cached vectors.

The cache identifies an embedding by passage text, encoder name and pinned
model revision. A temporary table maps cached vectors to the current run’s
document IDs and passage positions. When a sweep changes only the reranking
depth, the next run can reuse the passage embeddings.

## Reporting and reproducibility

Each run records its configuration, input fingerprints, package versions and
available Git revision information. The fingerprints help detect changes to
the documents or questions before [comparing runs](cli.md#check-for-regressions).

JSON preserves the detailed result for analysis through either interface.
A self-contained HTML report lets a reviewer explore rankings without starting
PostgreSQL or downloading models. CSV and Markdown provide smaller summaries.

## Known trade-offs

- **Document relevance and passage quality.** A correctly ranked manual can
  still yield a passage that omits the answer. A separate evidence analysis checks
  whether the supporting text survives the context budget.
- **Exact search and scale.** Exact vector search keeps approximation error
  out of strategy comparisons. Its cost grows with the passage count. A
  separate index benchmark measures approximate search under concurrent load.
- **Reranking depth and latency.** Scoring fewer candidates reduces model work.
  A relevant document below that cutoff cannot move up during reranking.
- **Cache reuse and storage.** Reusing embeddings speeds up repeated runs.
  The cache has no automatic eviction policy, so it grows as experiments add
  new passages or model revisions.

---

**Read more:** [Retrieval Lab](../README.md) · [Experiments (4)](../experiments/README.md) · [CLI](cli.md) · [Getting started](getting-started.md)
