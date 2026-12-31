# Retrieval Lab experiments

Each experiment includes the question, published results and commands to reproduce them. You can read the findings here without installing Retrieval Lab.

| Experiment | Question | Finding |
| --- | --- | --- |
| [Retrieval strategies](retrieval-strategies/README.md) | Is hybrid search worth the extra latency under a 50 ms P95 budget? | Only BM25 met the budget on both collections. Tuned hybrid gained 13 net hits on NFCorpus and one on SciFact. |
| [Stack Overflow duplicates](stack-overflow-duplicates/README.md) | Can a new question’s title identify a previously answered duplicate? | Vector search found a known duplicate in the first five suggestions for 243 of 384 questions. BM25 did so for 112. |
| [Vector indexing](vector-indexing/README.md) | How much speed can pgvector gain while preserving 95% of the exact nearest neighbors? | At 100,000 vectors, HNSW with search breadth 120 served 467–517 queries/s at 98.5–99.4% recall across three saved builds. |
| [Technical support](technical-support/README.md) | Can a five-question CI check catch a search regression? | Every strategy found the manual for `E104`. Only BM25 missed the same fault described as `probe disconnected`. |

**Start with [technical support](technical-support/README.md#inspect-the-miss-offline)** to inspect a saved ranking without a database or model downloads. For your own collection, follow the [CLI guide](../docs/cli.md#bring-your-own-data).

---

**Read more:** [Retrieval Lab](../README.md) · [Architecture](../docs/architecture.md) · [CLI](../docs/cli.md) · [Getting started](../docs/getting-started.md)
