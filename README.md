# Retrieval Lab

[![CI](https://github.com/ctxengineer/retrieval-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ctxengineer/retrieval-lab/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](pyproject.toml#L14)
[![Pyright strict](https://img.shields.io/badge/Pyright-strict-2D3748)](pyproject.toml#L124)
[![License MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

Retrieval Lab is a local CLI and typed Python SDK for reproducible retrieval
experiments. Use it to run a benchmark, inspect a missed query, replay the
procedure with one changed setting and measure the difference.

[Interactive report](experiments/retrieval-strategies/results/index.html) · [Quick start](#-quick-start) · [Experiments](experiments/README.md) · [Architecture](docs/architecture.md) · [CLI](docs/cli.md) · [Python SDK](docs/sdk.md)

---

**How do you choose a retrieval architecture and tell when a change makes it worse?**

I built Retrieval Lab to take some of the guesswork out of building search
systems. Should I use keyword search, vector search or a combination of
both? Is reranking worth the additional latency? How can I tell whether a
change improves the system or introduces new problems?

| Experiment                                                                   | What I found                                                                                | Engineering decisions                                                                                                                            |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| [Stack Overflow duplicates](experiments/stack-overflow-duplicates/README.md) | Switching from vector to hybrid search lost 68 hits and gained 11.                          | [Ranking](#-keyword-and-vector-search) · [Evaluation](#-testing-duplicate-search)                                                                |
| [Retrieval strategies](experiments/retrieval-strategies/README.md)           | Reranking 10 candidates covered as many claims as reranking 30, in less than half the time. | [RAG failures](#-when-fusion-buries-a-match) · [Evidence](#-where-evidence-gets-lost) · [Latency](#%EF%B8%8F-search-quality-on-a-latency-budget) |
| [Vector indexing](experiments/vector-indexing/README.md)                     | HNSW fell to 91.5% recall on one rebuild. A wider search cleared 98% on all three.           | [Index performance](#%EF%B8%8F-pgvector-under-load)                                                                                              |
| [Technical support](experiments/technical-support/README.md)                 | A single missed lookup can drop Recall@2 by 0.20.                                           | [Regression testing](#-replay-and-regression-checks) · [API design](#%EF%B8%8F-the-cli-and-python-sdk)                                           |

[![Hybrid k=10 has the highest NDCG@5 among four SciFact configurations within a 50 ms P95 budget.](experiments/retrieval-strategies/results/preview.png)](experiments/retrieval-strategies/results/index.html)

**[Try the interactive report](experiments/retrieval-strategies/results/index.html)** · On GitHub, select **Download raw file** and open `index.html` in your browser.
Move the latency slider to see which strategy scores highest within your budget.
The report works offline without installation.

## 🔍 Keyword and vector search

A technician searches for `E104`. A colleague types `probe disconnected`.
The fault reference says “The controller lost its sensor link.” BM25
matched the code, but neither word in the second query appears in the
manuals. Vector search compared query and passage embeddings and ranked
the right passage first for both.

I tested the same strategies on 56,047 previously answered Stack Overflow
questions. Given only a new question’s title, vector search found a known
duplicate in the top five for **243 of 384 queries**, compared with 112
for BM25. On a question about `_svn` versus `.svn`, though, BM25 ranked
the duplicate first and vector search placed it 14th.

[Investigate the Stack Overflow misses](experiments/stack-overflow-duplicates/README.md#why-the-rankings-changed) · [Inspect the manual lookup offline](experiments/technical-support/README.md#inspect-the-miss-offline)

## 🧩 When fusion buries a match

Why would a retrieval-augmented generation (RAG) pipeline lose a paper
that BM25 ranked first? I traced SciFact query `100` through each stage.
Vector search missed the paper in its top 50. Combining the two rankings
pushed the paper to **19th place**.

Reciprocal rank fusion adds `1 / (k + rank)` for each list containing
a paper. At the default `k = 60`, two 50th-place rankings earn `2/110`,
beating a single first-place result at `1/61`. Rescoring 30 candidates
with a cross-encoder restored the paper to first place. A reranker
limited to ten would never have seen it.

[Trace the ranking changes](experiments/retrieval-strategies/README.md#how-one-extra-hit-hid-33-changes)

## 🧪 Testing duplicate search

A Stack Overflow title edited after a question was marked as a duplicate
could give away the answer. I built a historical index from questions
answered in 2008 and used 2009 questions as queries. I searched only the
original titles and reserved duplicate links for evaluation.

I compared strategies on the same 384 queries and resampled the paired
differences 5,000 times. Vector search led hybrid search with reranking
by **11.6 percentage points of Recall@5** (95% bootstrap interval of
+7.6 to +15.9 points). Every query had a known duplicate, so the experiment
can’t estimate false alarms on genuinely new questions.

[Review the historical benchmark design](experiments/stack-overflow-duplicates/README.md#how-the-benchmark-works)

## 🗄️ pgvector under load

I benchmarked two approximate indexes in PostgreSQL with pgvector. My
target was to recover 95% of the top ten neighbors from exact cosine search.
With **one million synthetic vectors** and four concurrent clients,
IVFFlat with one probe cut 95th-percentile latency (P95) from 898.6 ms
to 6.3 ms at 98.8% neighbor recall on a single build.

At 100,000 vectors, HNSW with `ef_search = 40` reached 97.2% recall
on the first build but fell to 91.5% on the second rebuild. Increasing it
to 120 delivered 98.5–99.4% across all three builds at 467–517 queries/s.
That’s the setting I’d test first for a hard 95% requirement.

[Compare index builds, query throughput and write costs](experiments/vector-indexing/README.md)

## 📑 Where evidence gets lost

Did the sentences a researcher needed actually reach the model’s context?
I built an evaluator that replays saved rankings at different token budgets.
For 188 annotated SciFact claims, I packed the top five passages from
tuned hybrid search into 512 tokens. For 126 claims, the text contained
a complete explanation supporting or contradicting the claim.

| Where evidence went missing                             | Claims |
| ------------------------------------------------------- | -----: |
| No paper with annotated evidence reached the top five   |     26 |
| The selected passage omitted required sentences         |     18 |
| The evidence was present but the token limit cut it off |     18 |

**A larger context window could recover at most 18 of the 62 misses.**
Doubling the budget recovered 13. For 44 claims, the selected passages
lacked the evidence at any budget. I measured what a model could read.
Evaluating its answers would require a separate study.

[Explore the evidence analysis](experiments/retrieval-strategies/README.md#did-the-evidence-reach-the-reader) · [Replay a passage in Python](docs/sdk.md#inspect-delivered-evidence)

## ⚖️ Search quality on a latency budget

I compared five configurations across **623 test queries and 8,816
documents**. I used NDCG@5 to reward placing highly relevant documents
near the top. Tuned hybrid search scored highest within a 50 ms P95
budget on both collections. I’d still choose differently for each.

- **SciFact — keep BM25.** Hybrid search raised P95 from 8.4 to 38.1 ms
  for one net additional hit. The paired 95% interval for the ranking
  improvement included zero.
- **NFCorpus — test hybrid search under load.** It recovered 20 misses
  and lost seven hits. The ranking improvement held up in the paired
  comparison, and P95 stayed below 33 ms in all three single-client trials.

With a 250 ms budget, I’d test reranking ten candidates. In a single
SciFact trial, reducing the depth from 30 to ten cut P95 from **595 ms
to 243 ms**. Both settings covered 142 claims at 512 tokens, but the
sets differed. I’d inspect those differences and repeat the timings
before choosing a depth.

[Compare retrieval strategies](experiments/retrieval-strategies/README.md#test-results) · [Review the reranking experiment](experiments/retrieval-strategies/README.md#how-much-reranking-is-enough)

## 🔁 Replay and regression checks

I use `verify` to check whether a replay reproduced the original rankings
and `check` to decide whether a change introduced a regression.

A Stack Overflow replay reused cached embeddings and finished in 79
seconds instead of 145. Rankings and scores matched across **all 1,536
query and strategy pairs**. I report timing differences separately.

For pull requests, I use five questions about equipment manuals. Losing
`E104` alone would drop BM25’s Recall@2 by 0.20. CI checks each strategy
against the target branch’s baseline and fails on a drop greater than
0.02 in Recall, MRR or NDCG.

[Check the technical support baseline](experiments/technical-support/README.md#check-a-change-against-the-baseline) · [Review the Stack Overflow replay](experiments/stack-overflow-duplicates/README.md#reproducibility-and-limits)

## 🛠️ The CLI and Python SDK

I built the CLI and Python SDK around the same typed procedure. Each
saved execution gets a unique ID and an immutable JSON artifact. A replay
records its parent ID, so I can trace a result back to the original run.
I use `diff` to inspect what changed in the settings and `compare` to
measure the effect on individual queries.

You can preview a change to the published SciFact reranking sweep
without starting PostgreSQL or downloading models.

```bash
retrieval-lab get procedure @27a7d313 --json
retrieval-lab replay @27a7d313 --sweep rerank_count=5,10,20 --dry-run --json
```

For long sweeps, I save each completed configuration and its recovery
checkpoint in one PostgreSQL transaction. If a run stops halfway through,
`resume` checks that the inputs and environment still match before
continuing. The runner publishes the final artifact only after every
configuration succeeds.

[Experiment lifecycle](docs/architecture.md#experiment-lifecycle) · [CLI replay and verification](docs/cli.md#verify-a-replay) · [Typed Python experiments](docs/sdk.md#run-a-typed-experiment)

## 🚀 Quick start

### Setup

**1. Clone the repository**

```bash
git clone https://github.com/ctxengineer/retrieval-lab.git
cd retrieval-lab
```

**2. Start PostgreSQL with pgvector**

```bash
docker compose up --detach --wait db
```

You can skip this step if you only want to inspect the saved rankings.

**3. Install the CLI locally**

`uv` installs Retrieval Lab and its locked dependencies in the project’s
`.venv` using Python 3.13.

```bash
uv sync --locked
source .venv/bin/activate
```

In a new terminal, run `source .venv/bin/activate` again from the repository root.

For a separate test database and local checks, see
[Getting started](docs/getting-started.md#configure-a-test-database).

### Run an experiment

**Inspect the two searches**

Inspect the saved rankings without downloading models.

```bash
retrieval-lab inspect @04681629 --query q1
retrieval-lab inspect @04681629 --query q5
```

For `q1`, all four strategies rank `controllers/faults` first. For `q5`, BM25
reports `No matches`. The other three still rank the fault reference first.

**Run the benchmark**

The [technical support experiment](experiments/technical-support/#readme) uses the
saved baseline procedure to compare four strategies on five questions.
The first run downloads two models. With jq installed,
capture the reference from the compact JSON response.

```bash
candidate=$(retrieval-lab run experiments/technical-support --json | jq -r .ref)
retrieval-lab get metrics "$candidate" --json
retrieval-lab inspect "$candidate" --misses --limit 5
```

**Check for regressions**

```bash
retrieval-lab check @04681629 "$candidate" --html experiments/technical-support/results/check.html
```

Open `experiments/technical-support/results/check.html` to compare the runs.
The [check](docs/cli.md#check-for-regressions) exits with code 1 if any strategy
loses more than 0.02 in Recall, MRR or NDCG.

### Create your own experiment

```bash
retrieval-lab init experiments/my-experiment
retrieval-lab run experiments/my-experiment
```

The starter uses BM25 and includes a sample document and a labeled question.
Replace the files in `documents/` and update `questions.jsonl`
to [try your own data](docs/cli.md#bring-your-own-data). Run the same benchmark
command again to see your results.

When you finish benchmarking, stop PostgreSQL.

```bash
docker compose stop db
```

---

**Read more:** [Architecture](docs/architecture.md) · [Experiments (4)](experiments/README.md) · [CLI](docs/cli.md) · [Getting started](docs/getting-started.md)
