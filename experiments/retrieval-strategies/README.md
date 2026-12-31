# When is hybrid search worth the extra latency?

**If 95% of searches must return five documents within 50 ms, is it worth
adding vector search to BM25?**

**BM25 was the only configuration that met the 50 ms budget** on both
collections. I tested five configurations across 623 questions. A hit
means at least one relevant document appeared in the top five.

- **SciFact — keep BM25.** Tuned hybrid search raised median P95 from
  0.58 to 56.31 ms for one net additional hit. The confidence interval
  for the ranking change includes zero.
- **NFCorpus — retest hybrid search if the budget can move.** Tuned hybrid
  recovered 20 misses and lost seven hits. The ranking improvement held
  up, but P95 ranged from 52.4 to 53.8 ms across three trials. I’d test
  it under representative load before relaxing the limit.

[Interactive demo](results/index.html) · [Test results](#test-results) · [Query changes](#how-one-extra-hit-hid-33-changes) · [Reranking](#how-much-reranking-is-enough) · [Evidence coverage](#did-the-evidence-reach-the-reader) · [Methods](#what-the-comparison-controls) · [Reproduce the study](#reproduce-the-study)

## Test results

I split documents into 256-word passages with no overlap and kept the
best passage per document from each retriever. Hybrid search combines
up to 50 documents each from BM25 and exact vector search using reciprocal
rank fusion. The [training sweep](#how-the-settings-were-chosen) favored
`k = 10` over the default `k = 60`. A smaller constant gives more weight
to a high rank in either list.

A cross-encoder rescored the first 30 documents from **default fusion**.
I tested reranking with tuned fusion in a separate
[depth experiment](#how-much-reranking-is-enough).

| Collection | Strategy | Recall@5 | MRR@5 | NDCG@5 | P95 ms, median (range) |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact | BM25 | 0.6972 | 0.5903 | 0.6119 | 0.58 (0.57–0.58) |
|  | Vector | 0.6048 | 0.5107 | 0.5267 | 55.26 (52.11–55.78) |
|  | Hybrid k=60 | 0.6852 | 0.5875 | 0.6034 | 54.56 (52.30–56.86) |
|  | Hybrid k=10 | 0.7036 | 0.5986 | 0.6171 | 56.31 (55.93–57.85) |
|  | Hybrid k=60 + reranking | **0.7428** | **0.6567** | **0.6691** | 584.14 (580.73–588.79) |
| NFCorpus | BM25 | 0.1141 | 0.4925 | 0.3242 | 0.36 (0.36–0.36) |
|  | Vector | 0.1092 | 0.4735 | 0.3139 | 52.69 (51.80–53.38) |
|  | Hybrid k=60 | 0.1188 | 0.5117 | 0.3418 | 53.12 (52.79–53.48) |
|  | Hybrid k=10 | 0.1272 | 0.5255 | 0.3516 | 53.50 (52.41–53.76) |
|  | Hybrid k=60 + reranking | **0.1340** | **0.5647** | **0.3853** | 573.48 (572.10–574.23) |

Recall@5 measures the fraction of relevant documents retrieved. MRR@5
rewards finding the first relevant document early. NDCG@5 rewards placing
more relevant documents higher. Each latency cell shows the median and
range of three trial P95s.

**Why is recall so much lower on NFCorpus?** For 237 of its 323 questions,
more than five documents are relevant. Even a perfect ranking can only
retrieve five. Averaging `min(5, relevant) / relevant` across questions
gives a Recall@5 ceiling of **0.4624** on NFCorpus and **1.0000** on
SciFact. Compare strategies within each collection.

[All scores](results/scores.csv) · [Trial timings](results/timings.csv)

### Which differences held up?

Each cell shows the mean change in NDCG@5 with a paired 95% bootstrap
interval. Positive values favor the second setting.

| Change | SciFact | NFCorpus |
| --- | ---: | ---: |
| BM25 → hybrid k=60 | −0.0085 [−0.0414, +0.0214] | +0.0176 [+0.0020, +0.0331] |
| BM25 → hybrid k=10 | +0.0052 [−0.0248, +0.0333] | +0.0274 [+0.0119, +0.0421] |
| Hybrid k=60 → hybrid k=10 | +0.0137 [+0.0029, +0.0253] | +0.0098 [+0.0033, +0.0165] |
| Hybrid k=60 → rerank 30 | +0.0657 [+0.0298, +0.1035] | +0.0436 [+0.0252, +0.0626] |

Tuning fusion improved NDCG@5 over the default on both collections.
Only on NFCorpus did the entire interval for tuned hybrid versus BM25
fall above zero. The [paired estimates](results/paired.csv) include
Recall@5 and MRR@5 for each comparison.

## How one extra hit hid 33 changes

A recovery turns a miss into a hit. A loss removes the last relevant
result. Finding a second relevant document improves recall without
changing the hit count.

| BM25 → hybrid k=10 at K=5 | SciFact | NFCorpus |
| --- | ---: | ---: |
| Queries | 300 | 323 |
| BM25 misses | 86 | 122 |
| Recovered by hybrid | 17 | 20 |
| Lost by hybrid | 16 | 7 |
| Net additional hits by query | +1 | +13 |

The [60 changed queries](results/cases.csv) include the relevant document
IDs and ranks from trial one. The public demo omits benchmark text. Use
the IDs with the downloaded BEIR collections to read the documents.

On SciFact query `100`, BM25 ranked paper `4381486` first and vector
search missed it in the top 50. Tuned fusion left it outside the top
five. Default fusion put it at rank 19. On NFCorpus query `PLAIN-681`,
vector search ranked `MED-5017` first and default fusion pushed it to
rank 27. Reranking 30 candidates restored both documents to first place.
At depth 20 the cross-encoder would never have seen the second one.

### Which queries changed?

I grouped queries by how closely their vocabulary matched a relevant
document. Using the BM25 tokenizer, I measured the share of distinct
query tokens in each positively judged document and took the largest share.

| BM25 → hybrid k=10 | Queries | Recovered / lost | Δ NDCG@5 [95% interval] |
| --- | ---: | ---: | ---: |
| SciFact, under 50% overlap | 98 | 10 / 1 | +0.0701 [+0.0269, +0.1158] |
| SciFact, at least 50% | 202 | 7 / 15 | −0.0263 [−0.0642, +0.0094] |
| NFCorpus, under 50% | 98 | 10 / 2 | +0.0282 [+0.0083, +0.0510] |
| NFCorpus, at least 50% | 225 | 10 / 5 | +0.0270 [+0.0071, +0.0470] |

On SciFact, hybrid search gained nine hits below 50% overlap and lost
eight elsewhere. On NFCorpus, vector search alone beat
BM25 by 0.0593 NDCG@5 at low overlap and trailed it by 0.0406 at higher
overlap. Low overlap alone cannot establish that a query is a paraphrase.
A live service would also need relevance labels to route queries this way.

On 96 SciFact queries with a token mixing letters and digits, vector
search trailed BM25 by 0.1360 NDCG@5. NFCorpus had only three such
queries. The [query breakdown](results/slices.csv) also covers questions
with at least eight tokens, multiple relevant documents or a rare term
(present in at least one document and at most 0.1% of the collection).
Each group is paired with its complement. These exploratory groups
overlap, and the intervals do not test differences between groups.

## How much reranking is enough?

With a 750 ms budget, reranking produced the best NDCG@5 on both
collections. On NFCorpus it added 520 ms at P95 over default fusion. The
cross-encoder alone took 515–520 ms at P95 across trials. Recall improved
for 69 questions, stayed the same for 221 and fell for 33.

Could a smaller candidate pool fit a **250 ms budget**? After seeing
both test collections, I ran one exploratory trial per depth, keeping
fusion at `k = 10` and returning five documents throughout. The demo’s
budget selector uses only the repeated study.

| Depth | SciFact NDCG@5 | P95 ms | NFCorpus NDCG@5 | P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.6277 | 144.5 | 0.3633 | 139.5 |
| 10 | 0.6648 | 248.4 | 0.3749 | 231.8 |
| 20 | 0.6664 | 440.9 | 0.3814 | 413.8 |
| 30 | 0.6691 | 589.9 | 0.3851 | 584.0 |

**I’d test depth 10 next.** It cut P95 by about 60% relative to depth 30
on each collection. On SciFact, that left just 1.6 ms of headroom.
The paired NDCG@5 changes were −0.0043
[−0.0215, +0.0110] on SciFact and −0.0102 [−0.0232, +0.0020] on NFCorpus.
Both intervals allow losses greater than 0.02, so these measurements
cannot establish equivalence. Depth five can only reorder the existing
top five and trails depth 30 on both collections.

The [depth measurements](results/depths.csv) include stage timings, run
IDs and paired changes against both tuned hybrid alone and depth 30.
The [SciFact](results/scifact-depth.json) and [NFCorpus](results/nfcorpus-depth.json)
runs used the main study’s CPU thread limits and model revisions.
The CSV records the original source revision for each run. I’d repeat the timings on
an idle target machine and check a fresh query sample before choosing a depth.

## Did the evidence reach the reader?

Of 300 SciFact claims, 188 have [sentence-level annotations](https://github.com/allenai/scifact/blob/master/doc/data.md)
that identify supporting or contradicting evidence. I matched claims to
BEIR by ID and text and excluded the 112 without annotations. NFCorpus
has no equivalent labels in this study.

A document qualifies when its delivered passage contains **every sentence
of at least one annotated explanation**. The [context evaluator](../../src/retrieval_lab/context.py)
packs passages in rank order and clips the last one at a WordPiece boundary.
The pinned MiniLM tokenizer counts passage text only, excluding the query,
prompt, padding and special tokens.

| At 512 tokens | Precision | Recall | No evidence doc | Incomplete chunk | Budget loss | Covered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.315 | 0.670 | 24 | 14 | 22 | 128 |
| Vector | 0.260 | 0.567 | 37 | 21 | 20 | 110 |
| Hybrid k=60 | 0.295 | 0.625 | 31 | 18 | 18 | 121 |
| Hybrid k=60 + top 30 | 0.348 | 0.731 | 10 | 19 | 17 | 142 |
| Hybrid k=10 | 0.306 | 0.652 | 26 | 18 | 18 | 126 |
| Hybrid k=10 + top 10 | 0.348 | 0.734 | 15 | 17 | 14 | 142 |

Precision is the fraction of delivered passages that qualify, with zero
for empty context. Recall is the fraction of annotated evidence documents
that qualify. Both are averages across claims. The final four columns
account for all 188 claims exactly once.

- **No evidence document.** No annotated source reached the top five.
- **Incomplete chunk.** An annotated source arrived, but none of the
  selected passages contained a complete explanation.
- **Budget loss.** A complete explanation was available before clipping,
  but none survived the token limit.
- **Covered.** At least one complete explanation reached the reader.

**A larger context window could recover at most 18 of the 62 misses**
for tuned hybrid search at 512 tokens. Even the full passages missed 44
claims. Across the [four budgets](results/context.csv), coverage rose
from 78 claims at 256 tokens to 126 at 512, 139 at 1,024 and 144 with
no limit.

**Equal coverage can hide different failures.** At 512 tokens, reranking
ten candidates gained 20 claims and lost four compared with tuned hybrid
alone. Reranking 30 with the same fusion settings gained 21 and lost five.
Both depths covered 142 claims, but the sets differed.

Annotations may omit useful evidence. This study generated no answers.
The [SDK](../../docs/sdk.md#inspect-delivered-evidence) can check citations
against delivered passages given an independent correctness judgment.

## What the comparison controls

I used two [BEIR collections](https://github.com/beir-cellar/beir).
[SciFact](results/strategy-comparison.json) pairs 300 test claims with
5,183 scientific abstracts. [NFCorpus](results/nfcorpus.json) pairs 323
questions with 3,633 medical documents. SciFact test results were visible
during development. I transferred the settings to NFCorpus without
further tuning.

### How the settings were chosen

I optimized Recall@5 on the SciFact training split because a reranker
cannot recover a document outside its candidate pool. On the test sets
I prioritized NDCG@5 because the order and relevance grades matter
when the reader has limited space. Each training setting ran once.

- **[Chunking](results/chunking-sweep.json)** — I compared six BM25 settings
  on 809 questions. Fixed 256-word windows scored 0.7023 Recall@5 and
  recursive 512-word windows scored 0.7007. The paired interval for the
  difference included zero, so I kept the simpler fixed windows.
- **[Fusion](results/hybrid-tuning.json)** — I crossed three candidate
  depths with three fusion constants on the same 809 questions. With
  50 candidates per source, lowering `k` from 60 to 10 raised Recall@5
  from 0.7221 to 0.7521. I kept both settings for testing.
- **[Reranking depth](results/reranking-depth.json)** — On 200 training
  questions sampled with seed 42, reducing depth from 30 to 20 cut P95
  from 583 to 419 ms. The estimated change in Recall@5 was +0.0017
  [−0.0217, +0.0250]. I retained depth 30 for the repeated trials.

### Measurement protocol and limits

- **Models and hardware** — Vector search uses `multi-qa-MiniLM-L6-cos-v1`
  with exact cosine distance in pgvector. The cross-encoder is
  `ms-marco-MiniLM-L6-v2`. The [manifest](results/manifest.json) records
  model revisions, checksums, package versions and thread limits. The
  main study ran on macOS arm64 with 10 logical CPUs and six OpenMP and
  MKL threads. All runs used a clean checkout of `b839fb9`.
- **Timing** — After one untimed warm-up per strategy, I timed sequential
  searches, including query encoding and reranking where applicable.
  The query timer excludes model loading, indexing and evaluation. P95 uses
  the nearest rank. Hardware, cache state, run order and concurrent load
  can change the timings.
- **[Scoring](../../src/retrieval_lab/statistics.py)** — Each question gets
  equal weight. Unjudged documents score zero. Reciprocal rank is zero
  on a miss. NDCG divides the sum of `grade / log2(rank + 1)` by the
  ideal top-five score.
- **Uncertainty** — Quality scores matched per question across the three
  trials. Repeating a trial adds timing observations without increasing
  the query sample. I resampled paired questions 2,000 times with seed
  42. The intervals exclude hardware variation and have no correction
  for multiple comparisons.

**Cache state matters.** Building the NFCorpus vector index took 59.0
seconds in trial one, with 5,042 new embeddings and nine cached. The
next two builds reused all 5,051 unique embeddings and took 123 and
126 ms. Strategies share source indexes within a run, so adding index
times across rows would count the same work multiple times.

## Reproduce the study

Run commands from the repository root after [project setup](../../README.md#setup).
Open [the interactive demo](results/index.html) locally to explore the
published measurements without installing models or running PostgreSQL.

### Rebuild the demo offline

The demo uses the committed CSV files, manifest and equipment example.
With dependencies installed, rebuild it and compare it byte for byte
with the published HTML.

```bash
mkdir -p .retrieval-lab
uv run --locked retrieval-lab study demo .retrieval-lab/demo.html
cmp experiments/retrieval-strategies/results/index.html .retrieval-lab/demo.html
```

### Reproduce the comparison

Start PostgreSQL for live runs. The CLI downloads datasets and models on
first use. These commands run one trial per collection and save the
rankings in this experiment’s `results/` directory.

```bash
docker compose up --detach --wait db
retrieval-lab run scifact --strategies bm25,hybrid --rrf-k 10
retrieval-lab run nfcorpus --strategies bm25,hybrid --rrf-k 10
```

Replace `@REF` with the SciFact reference printed by the first run to
inspect gains, losses and the paper that fell out of the top five.

```bash
retrieval-lab compare @REF --strategies bm25,hybrid --gains --all
retrieval-lab compare @REF --strategies bm25,hybrid --losses --all
retrieval-lab inspect @REF --query 100
```

The published JSON artifacts contain the resolved procedure, aggregate
measurements and SHA-256 of each original archive. They omit per-query
rankings. To trace the default fusion and reranking stages, run
`retrieval-lab replay @26e284c3` and inspect query `100` using the **new**
reference. The manifest preserves the original filenames used during
collection.

### Run all trials and sweeps

With PostgreSQL running, choose a fresh directory to preserve earlier
results. Allow time for CPU inference and the initial downloads.

```bash
uv run --locked retrieval-lab study run .retrieval-lab/study --include-depths
uv run --locked retrieval-lab study diagnose .retrieval-lab/study --include-depths
uv run --locked retrieval-lab study evidence .retrieval-lab/study --include-depths
uv run --locked retrieval-lab study analyze .retrieval-lab/study
```

After an interruption, add `--resume` to `study run` to validate and skip
completed trials. The main study produces 15 trial files covering 31
configurations and 49 strategy measurements. The optional depth sweeps add
two files and eight measurements. Omit `--include-depths` from the first
three commands to run the original design.

Diagnostics use checksum-verified BEIR archives. Evidence replay downloads
the pinned SciFact annotations and tokenizer. Run `analyze` last to include
the supplementary tables. Open `.retrieval-lab/study/index.html` for the
dashboard and trial-one rankings. Compare `.retrieval-lab/study/results/`
with the [reference summaries](results/). Run IDs, hashes of newly generated
files and wall times will vary. Keep the trial JSON files for reanalysis.

### Regression checks

[CI](../../.github/workflows/ci.yml) runs the [five-question equipment
benchmark](../technical-support/README.md#check-a-change-against-the-baseline)
on pushes and pull requests to `main`. A single miss can cost 0.20 Recall@2.

To check all five configurations against published scores on both test
splits, use a fresh output directory with PostgreSQL running.

```bash
uv run --locked retrieval-lab study quality strategy-comparison .retrieval-lab/gate
uv run --locked retrieval-lab study quality nfcorpus .retrieval-lab/gate
```

The study checks corpus and question fingerprints, sample sizes and
cutoffs against the manifest and scores. A drop greater than 0.02 in
Recall, MRR or NDCG fails the check. P95 is advisory. Each command prints
a Markdown summary without benchmark text.

To check saved trial-one rankings without inference, point both commands
at the local trial directory and add `--replay`. Stop the service with
`docker compose stop db` when finished.

---

**Read more:** [Retrieval Lab](../../README.md) · [Experiments (4)](../README.md) · [Vector indexing experiment](../vector-indexing/README.md)
