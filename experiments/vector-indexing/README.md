# Vector search under load

**Which pgvector index serves the most queries per second while recovering at least 95% of the exact top ten neighbors?**

At **100,000 vectors**, HNSW with `ef_search = 120` was the only approximate setting to clear 95% recall in all three builds. It served **467–517 queries/s** across four clients. At 40 it served 736–931 queries/s, but recall fell to 91.5% in one build.

At **one million vectors**, IVFFlat with one probe reached **98.8% recall** at **1,043 queries/s** on a single build. We left HNSW out of this run to limit build time, so the two indexes can only be compared directly at 100,000 rows.

**Neighbor recall@10** measures how many of the ten closest vectors by exact cosine distance also appear in the approximate top ten, averaged over queries. This synthetic workload isolates index accuracy. The [retrieval study](../retrieval-strategies/README.md) measures document relevance using human judgments.

## 100,000 vectors

The table shows the original run. Exact search supplied the reference neighbors for each query.

| Access path | Neighbor recall@10 | P95 ms, 1 client | P95 ms, 4 clients | Queries/s, 4 clients |
| --- | ---: | ---: | ---: | ---: |
| Exact | 1.000 | 48.2 | 72.0 | 59.3 |
| IVFFlat, 1 probe | 0.610 | 1.9 | 2.3 | 2,247 |
| IVFFlat, 18 probes | 0.809 | 5.6 | 7.5 | 730 |
| HNSW, ef_search 40 | 0.972 | 4.6 | 6.2 | 931 |
| HNSW, ef_search 120 | 0.993 | 7.7 | 13.0 | 467 |

**The fastest setting missed 390 of 1,000 neighbors.** With one probe, IVFFlat searched just one of 316 lists. Even 18 probes recovered only 80.9%. On this first build, raising HNSW’s search breadth from 40 to 120 recovered another 21 neighbors but cut throughput from 931 to 467 queries/s.

**Writes change the decision.** HNSW took 43.5 seconds to build and 2.51 seconds to append 1,000 rows. IVFFlat took 7.7 seconds to build and 0.10 seconds for the same append. For frequent updates, measure both costs alongside query latency.

[Original 100k measurements](results/ann-100k.csv)

### HNSW rebuilds with four clients

| Saved build | Recall at 40 | Queries/s at 40 | Recall at 120 | Queries/s at 120 |
| --- | ---: | ---: | ---: | ---: |
| [Original](results/ann-100k.json) | 97.2% | 931 | 99.3% | 467 |
| [Rebuild 1](results/ann-100k-rebuild-1.json) | 95.3% | 736 | 99.4% | 517 |
| [Rebuild 2](results/ann-100k-rebuild-2.json) | 91.5% | 861 | 98.5% | 515 |

The same seed produced identical vectors and queries. Rebuilding the index changed the neighbors HNSW found. With a search breadth of 40 the first build cleared the target by 22 neighbors, the first rebuild cleared it by three, and the second rebuild missed by 35.

For a hard 95% requirement, I’d start at 120 and repeat the test on representative data. Even the lowest measured recall at 120 cleared the target by 3.5 percentage points. Three builds cannot establish a guarantee.

## One million vectors

| Access path | Neighbor recall@10 | P95 ms, 1 client | P95 ms, 4 clients | Queries/s, 4 clients |
| --- | ---: | ---: | ---: | ---: |
| Exact | 1.000 | 493.0 | 898.6 | 5.5 |
| IVFFlat, 1 probe | 0.988 | 13.1 | 6.3 | 1,043 |
| IVFFlat, 32 probes | 0.991 | 44.8 | 37.7 | 122 |

Searching a single list out of 1,000 met the target on this build. Moving to 32 probes recovered three more neighbors out of 1,000 and reduced throughput by 88%. IVFFlat took 124.9 seconds to build and 1.70 seconds to append 10,000 rows.

The clusters grew denser and the list count changed between runs. Those changes make it hard to isolate the effect of scale on recall. The four-client measurements followed the single-client runs over the same queries. I’d repeat the build and vary run order before choosing a probe count for production.

[1M measurements](results/ann-1m.csv) · [Saved run](results/ann-1m.json)

## Reproduce the experiment

After [project setup](../../README.md#setup), run from the repository root with PostgreSQL running. The CLI generates the vectors locally. Allow several GiB of database disk space for the million-row run.

```bash
retrieval-lab replay @21d37721
retrieval-lab replay @0eebae66
```

Each command reads the corresponding saved procedure and writes a new artifact in `experiments/vector-indexing/results/`. To inspect the published measurements without starting PostgreSQL, use `retrieval-lab snapshot @21d37721` or `retrieval-lab snapshot @0eebae66`.

## Index protocol

- The [generator](../../src/retrieval_lab/indexing.py) uses seed 42 to create
  2,048 Gaussian centers in 384 dimensions. Each row and query samples a
  center uniformly and adds independent Gaussian noise with standard
  deviation 1.25 per dimension. Queries use a separate seed. Each access
  path sees identical data within a scale. Index construction may vary.
- IVFFlat partitions the rows into lists. The probe count controls how many lists a query searches. HNSW builds a graph with `m = 12` and `ef_construction = 48`. Its `ef_search` controls the search breadth. The CSV files record these query settings as `effort`, with zero for exact search. They also include P50 latency, index sizes and build parameters.
- Build on 99% of the data, append the remainder by binary COPY and run
  ANALYZE. Append time includes generating and sending that batch. Use
  unlogged tables in a local PostgreSQL container, PostgreSQL 17.12 with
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
