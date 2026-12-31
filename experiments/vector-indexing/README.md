# Vector search under load

**Which pgvector index serves the most queries per second while recovering at least 95% of the exact top ten neighbors?**

At **100,000 vectors**, HNSW with `ef_search = 40` was the fastest setting to clear 95% recall in all three saved builds. Across four clients, it served **773–1,000 queries/s**. Increasing the search breadth to 120 raised the lowest observed recall from 95.4% to 98.9% and roughly halved throughput.

At **one million vectors**, IVFFlat with 32 probes reached **96.0% recall** at **119 queries/s**. We left HNSW out of this run to limit build time, so the two indexes can only be compared directly at 100,000 rows.

**Neighbor recall@10** measures how many of the ten closest vectors by exact cosine distance also appear in the approximate top ten, averaged over queries. This synthetic workload isolates index accuracy. The [retrieval study](../retrieval-strategies/README.md) measures document relevance using human judgments.

## 100,000 vectors

The table shows the original run. Exact search supplied the reference neighbors for each query.

| Access path | Neighbor recall@10 | P95 ms, 1 client | P95 ms, 4 clients | Queries/s, 4 clients |
| --- | ---: | ---: | ---: | ---: |
| Exact | 1.000 | 48.2 | 79.3 | 56.6 |
| IVFFlat, 1 probe | 0.555 | 2.0 | 3.0 | 2,079 |
| IVFFlat, 18 probes | 0.756 | 6.2 | 7.5 | 797 |
| HNSW, ef_search 40 | 0.954 | 5.4 | 8.1 | 823 |
| HNSW, ef_search 120 | 0.994 | 7.9 | 11.5 | 448 |

**The fastest setting missed nearly half the neighbors.** With one probe, IVFFlat searched just one of 316 lists. Even 18 probes recovered only 75.6%. Increasing HNSW’s search breadth from 40 to 120 recovered another four percentage points but cut throughput from 823 to 448 queries/s.

**Writes change the decision.** HNSW took 57.6 seconds to build and 2.98 seconds to append 1,000 rows. IVFFlat took 7.9 seconds to build and 0.10 seconds for the same append. For frequent updates, measure both costs alongside query latency.

[Original 100k measurements](results/ann-100k.csv)

### HNSW rebuilds with four clients

| Saved build | Recall at 40 | Queries/s at 40 | Recall at 120 | Queries/s at 120 |
| --- | ---: | ---: | ---: | ---: |
| [Original](results/ann-100k.json) | 95.4% | 823 | 99.4% | 448 |
| [Rebuild 1](results/ann-100k-rebuild-1.json) | 95.8% | 1,000 | 98.9% | 527 |
| [Rebuild 2](results/ann-100k-rebuild-2.json) | 96.1% | 773 | 99.3% | 401 |

Two earlier exploratory rebuilds missed the target at `ef_search = 40`. Their artifacts were unavailable, so the table uses two fresh replays of the original procedure ([first rebuild](results/ann-100k-rebuild-1.json), [second rebuild](results/ann-100k-rebuild-2.json)). The seed fixes the vectors and queries, but index construction can vary. The original run also lacks a full environment record.

For a hard 95% requirement, test both settings across repeated builds on your data. The smallest margin at 40 was just four neighbors out of 1,000. At 120, even the lowest measured recall cleared the target by 3.9 percentage points.

## One million vectors

| Access path | Neighbor recall@10 | P95 ms, 1 client | P95 ms, 4 clients | Queries/s, 4 clients |
| --- | ---: | ---: | ---: | ---: |
| Exact | 1.000 | 597.0 | 967.2 | 4.7 |
| IVFFlat, 1 probe | 0.937 | 5.9 | 5.5 | 1,034 |
| IVFFlat, 32 probes | 0.960 | 41.2 | 37.7 | 119 |

Searching a single list out of 1,000 fell 1.3 percentage points short of the recall target. Moving to 32 probes met the target and brought four-client P95 down to 37.7 ms from 967.2 ms for exact search. IVFFlat took 124 seconds to build and 1.74 seconds to append 10,000 rows.

The clusters grew denser and the list count changed between runs. Those changes make it hard to isolate the effect of scale on recall. Four clients saw slightly lower IVFFlat P95 than one client on a later pass over the same queries. Cache state and run order were uncontrolled.

[1M measurements](results/ann-1m.csv) · [Saved run](results/ann-1m.json)

## Reproduce the experiment

After [project setup](../../README.md#setup), run from the repository root with PostgreSQL running. The CLI generates the vectors locally. Allow several GiB of database disk space for the million-row run.

```bash
retrieval-lab replay @f2318285
retrieval-lab replay @122fd98e
```

Each command reads the corresponding saved procedure and writes a new artifact in `experiments/vector-indexing/results/`. To inspect the published measurements without starting PostgreSQL, use `retrieval-lab snapshot @f2318285` or `retrieval-lab snapshot @122fd98e`.

## Index protocol

- The [generator](../../src/retrieval_lab/indexing.py) uses seed 42 to create
  2,048 Gaussian centers in 384 dimensions. Each row and query samples a
  center uniformly and adds independent Gaussian noise with standard
  deviation 1.25 per dimension. Queries use a separate seed. Each access
  path sees identical data within a scale. Index construction may vary.
- IVFFlat partitions the rows into lists. The probe count controls how many lists a query searches. HNSW builds a graph with `m = 12` and `ef_construction = 48`. Its `ef_search` controls the search breadth. The CSV files record these query settings as `effort`, with zero for exact search. They also include P50 latency, index sizes and build parameters.
- Build on 99% of the data, append the remainder by binary COPY and run
  ANALYZE. Append time includes generating and sending that batch. Use
  unlogged tables in the local Compose service, PostgreSQL 17.12 with
  pgvector 1.0.0, four virtual CPUs, about 4 GiB RAM, 128 MiB shared buffers
  and 512 MiB maintenance memory. Parallel query and index workers are off.
- Verify the plan and warm up once per connection. Run the same 100 queries
  first sequentially and then split across four clients. Each client waits
  for its results before sending another query. P95 includes client round
  trips. Throughput divides the query count by wall time. Each build has
  one trial per setting. Cache state, shared resources and the synthetic cluster distribution
  limit generalization. Repeat on representative data and update patterns.

---

**Read more:** [Retrieval Lab](../../README.md) · [Experiments (4)](../README.md) · [Stack Overflow duplicates experiment](../stack-overflow-duplicates/README.md)
