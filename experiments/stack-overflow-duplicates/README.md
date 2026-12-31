# Finding duplicate questions on Stack Overflow

**Given only the title of a new question, which search strategy is most likely to find a previously answered duplicate in five suggestions?**

Vector search found a known duplicate for **243 of 384 questions** and put it first 152 times. It recovered 43 more questions than the next best strategy, reranking, and had lower tail latency. The search covered 56,047 previously answered questions.

| Strategy | Questions with a hit in the top 5 | Recall@5 | MRR@5 | NDCG@5 | P95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Vector** | **243** | **62.8%** | **0.486** | **0.518** | 60.6 ms |
| Hybrid + reranker | 200 | 51.3% | 0.363 | 0.397 | 99.1 ms |
| Hybrid | 186 | 47.4% | 0.327 | 0.360 | 62.6 ms |
| BM25 | 112 | 28.5% | 0.203 | 0.219 | **2.6 ms** |

**Recommendation.** Use vector search to suggest related questions if the application can afford roughly 60 ms of local search time at P95. BM25 is the fastest option, but it missed 138 questions that vector search found. Keep a human in the loop for duplicate decisions. All four strategies missed every known target on 124 questions.

A hit means at least one linked target appeared. Recall averages the fraction of targets found for each question. The numbers differ because 13 questions have multiple targets. MRR rewards finding the first target early. NDCG rewards putting more of the targets near the top.

Vector search led reranking by **11.6 percentage points of Recall@5** (paired 95% bootstrap interval of +7.6 to +15.9 points across 5,000 resamples). [Full measurements](results/metrics.csv) · [Experiment settings](results/procedure.json)

## Reproduce the experiment

Complete the [project setup](../../README.md#setup), including PostgreSQL, and make sure `curl` is available. Run these three commands from the repository root with the virtual environment active.

```bash
uv run --script experiments/stack-overflow-duplicates/prepare.py

retrieval-lab validate experiments/stack-overflow-duplicates

retrieval-lab run \
  --experiment experiments/stack-overflow-duplicates \
  --procedure experiments/stack-overflow-duplicates/results/procedure.json
```

The first command uses DuckDB 1.4.4 to prepare the data. It downloads about 1.17 GB of Parquet files on first use, resumes interrupted transfers and verifies each SHA-256 before reading. Subsequent runs reuse the files in `.retrieval-lab/stack-overflow-duplicates/`. The benchmark also downloads two models on first use.

Validation should print `56047 documents, 384 queries, 0 errors`. The final command prints a table and a new `@…` reference. It saves the full run in this experiment’s `results/` directory. The raw files, generated JSONL and execution artifacts stay local.

## Why the rankings changed

- **BM25 missed different wording.** On the 208 queries sharing less than 20% of their word tokens with the closest linked title, BM25 found a target 9 times. Vector search found one 92 times. Even vector search found only 5 of the 35 cases with no shared words.
- **Vector search missed an exact identifier.** A [Subversion question](https://stackoverflow.com/q/676916) turned on the difference between `_svn` and `.svn`. BM25 put the [linked question](https://stackoverflow.com/q/12107) first. The vector candidate list placed it 14th.
- **Fusion demoted a strong match.** For a [sorting comparison](https://stackoverflow.com/q/680541), vector search ranked the [target](https://stackoverflow.com/q/70402) first. BM25 missed it in its first 50 candidates. Fusion pushed it to 14th, behind a [linked-list question](https://stackoverflow.com/q/7685) that both searches ranked highly. Reranking restored the target to second. Across the sample, switching from vector to hybrid lost 68 hits and gained 11.
- **Reranking lost the user’s intent.** A [Windows user](https://stackoverflow.com/q/1960750) wanted to identify the process using port 80. Hybrid put the [matching question](https://stackoverflow.com/q/48198) first. The reranker moved it to sixth and put a [C socket question](https://stackoverflow.com/q/169121) first.

<details>
<summary>Inspect a failure and reproduce the comparison</summary>

Replace the example reference with the one your run printed. The recorded ranks in `relevant_stages` show where a linked document entered or left the candidate list.

```bash
ref=@1234abcd
retrieval-lab inspect "$ref" --query 680541 --snippets
retrieval-lab compare "$ref" --strategies vector,hybrid --losses --count
retrieval-lab compare "$ref" --strategies rerank,vector
```

To reproduce the word-overlap counts and shared misses, run this optional check from the same shell. It joins query IDs to local labels using the Python standard library.

```bash
retrieval-lab inspect "$ref" --all --json | python -c '
import json, sys
from pathlib import Path

labels = Path("experiments/stack-overflow-duplicates/labels.jsonl")
overlap = {q["id"]: q["overlap"] for q in map(json.loads, labels.read_text().splitlines())}
rows = json.load(sys.stdin)["items"]
hits = {row["strategy"]: set() for row in rows}
for row in rows:
    if row["metrics"]["recall"] > 0:
        hits[row["strategy"]].add(row["query"])
for name, ids in hits.items():
    print(name, "below 20%", sum(overlap[i] < 0.2 for i in ids),
          "zero overlap", sum(overlap[i] == 0 for i in ids))
print("Missed by all", len(set(overlap).difference(*hits.values())))
'
```

Overlap is the maximum Jaccard similarity between the case-folded word sets of the query and each linked title. This analysis uses the answer key and cannot choose a strategy at query time.

</details>

## How the benchmark works

1. **Build a historical index.** Include surviving 2008 questions with a surviving answer posted between the question’s creation and the end of 2008 UTC. Keep every eligible distractor, including questions with no duplicate links. Exclude one punctuation-only title.
2. **Construct relevance judgments.** Select 2009 questions with a direct duplicate link into that index. Each [type 3 link](https://meta.stackexchange.com/questions/226837/what-is-the-meaning-of-postlinks-table) gives its target grade 1. All 398 targets had an answer before their query. The sample has 371 single-target queries, 12 with two targets and one with three.
3. **Prevent leakage.** Search only the [initial titles](https://meta.stackexchange.com/questions/2677/database-schema-documentation-for-the-public-data-dump-and-sede) from PostHistory on both sides. Later edits, closure notices, answers, vote counts and links never enter the ranking. Exclude exact title matches after Unicode case folding and word tokenization. Never reuse a target across queries.
4. **Fix the sample and settings.** [prepare.py](prepare.py) sorts 1,169 eligible queries by SHA-256 of `so-2009:` plus the decimal post ID and takes the first 384 that pass the filters. All methods use the same questions. No parameters were tuned on these queries.

Hybrid combines the top 50 BM25 and vector results using reciprocal rank fusion with a constant of 60. The reranker scores the first 30 fused candidates. The [procedure](results/procedure.json) fixes the cutoff, chunking, seed and bootstrap settings.

## Reproducibility and limits

The [CSV](results/metrics.csv) contains two executions of this procedure. The table above uses the first, `@891aef7a`. It encoded 56,020 unique inputs in a run lasting 148 seconds. The replay, `@d62ba389`, reused the embeddings and took 82 seconds. Both produced identical rankings, scores and metrics for all 1,536 query and strategy pairs on the same machine. These references identify the published measurements. Your own runs get new IDs.

- **Scope.** The sample covers surviving posts with a known duplicate. The links were recorded in 2013–2024. Other questions may also answer the query. The benchmark cannot estimate false alarms on new questions or whether an answer satisfied the user.
- **Uncertainty.** The interval reflects variation across these queries. It does not capture missing labels, topic clustering or changes in programming practice since 2009.
- **Latency.** P95 measures individual searches after warm-up on an Apple M1 Pro CPU. It excludes indexing, model loading and network overhead. The replay measured 60.8 ms for vector search. Hardware, concurrent traffic and model versions can change timings and close rankings.

<details>
<summary>Environment and prepared input checksums</summary>

The published runs used Retrieval Lab 0.1.0 at commit `b839fb9`, Python 3.13.18, PostgreSQL 17.12 and pgvector 1.0.0. The models were [multi-qa-MiniLM-L6-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1/tree/b207367332321f8e44f96e224ef15bc607f4dbf0) and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).

| Prepared file | SHA-256 printed by the preparation script |
| --- | --- |
| `documents.jsonl` | `7e2387d03f155dbc8aacba3b2eee36638c3336bf1222b94cd97e14895e767c91` |
| `questions.jsonl` | `28c7b247d8e66fb574c46333a165e56ef814cbf806e6bfac1adbd00690d8da7e` |

The CSV records the source revision and fingerprints for the Python code, documents and queries. Use `retrieval-lab get manifest "$ref"` to see those alongside the raw file checksums.

</details>

## Data sources and attribution

Stack Overflow contributors wrote the titles. The [ClickHouse public dataset](https://clickhouse.com/docs/guides/clickhouse/data-modelling/denormalization) provides the original Parquet files. [provenance.json](provenance.json) contains the full SHA-256 values used to verify each download.

| Source | Purpose | SHA-256 prefix |
| --- | --- | --- |
| [Posts 2008](https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/optimized/posts/2008.parquet) | Questions and answer timestamps | `f84637de09df` |
| [PostHistory 2008](https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/optimized/posthistory/2008.parquet) | Original candidate titles | `6337fb376aea` |
| [PostHistory 2009](https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/optimized/posthistory/2009.parquet) | Original query titles | `52d8c6280b37` |
| [PostLinks](https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/optimized/postlinks.parquet) | Duplicate judgments | `3d103222b034` |

The selected 2008–2009 title revisions carry [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/) under [Stack Overflow’s licensing policy](https://stackoverflow.com/help/licensing). Preparation trims surrounding whitespace and stores literal text. Local `attribution.jsonl` records post URLs, author IDs where available and the license. Local `labels.jsonl` retains the answer and link dates used to audit the split.

---

**Read more:** [Retrieval Lab](../../README.md) · [Experiments (4)](../README.md) · [Technical support experiment](../technical-support/README.md)
