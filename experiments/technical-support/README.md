# Finding the right equipment manual

**Can search find the same fault from an error code and a description of the symptoms?**

All four strategies ranked the [fault reference](documents/controllers/faults.md#e104) first for `E104`. When the technician typed `probe disconnected`, BM25 returned nothing. Neither word appears in the manuals. Vector search, hybrid search and reranking all found the right passage first.

> The controller lost its sensor link.

## What the five questions test

The [saved baseline](results/baseline.json) uses four short Markdown manuals and [five labeled questions](questions.jsonl) written for this project. Each manual fits in one 256-word chunk. The benchmark returns up to two documents per question.

| Strategy | Questions with a hit | Recall@2 | MRR@2 | NDCG@2 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 4/5 | 0.80 | 0.80 | 0.7719 |
| Vector | 5/5 | 1.00 | 1.00 | 0.9719 |
| Hybrid | 5/5 | 1.00 | 1.00 | 0.9719 |
| Hybrid + reranking | 5/5 | 1.00 | 1.00 | 0.9719 |

The other three questions show why one score can hide a regression.

- **Order matters.** For `firmware version` (q2), every strategy ranked the [compatibility table](documents/compatibility.md) above the [display manual](documents/controllers/display.md). Both are relevant, but the manual tells the technician where to look. Putting the lower-graded answer first costs NDCG even with perfect recall.
- **Intent changes the answer.** For `S-30 minimum firmware` (q3), the compatibility table belongs first. It gives the required version, v2.4.
- **One hit can be incomplete.** For `duplicate address E207` (q4), the [fault reference](documents/controllers/faults.md#e207) and [gateway diagnostics](documents/gateway.md) are equally relevant. Finding one at rank one and missing the other would earn full reciprocal rank but only half credit for recall.

## Inspect the miss offline

After [project setup](../../README.md#setup), run from the repository root. These commands read the saved rankings without PostgreSQL or model downloads. The comparison identifies q5 as the only question vector search recovered.

```bash
retrieval-lab compare @a8417ea1 --strategies bm25,vector --gains
retrieval-lab inspect @a8417ea1 --query q5 --strategy vector --snippets
```

## Check a change against the baseline

With PostgreSQL running and `jq` installed, run all four strategies and compare them with the saved baseline. The first run downloads the encoder and reranker.

```bash
candidate=$(retrieval-lab run experiments/technical-support --json | jq -er .ref)
retrieval-lab check @a8417ea1 "$candidate" --format markdown \
  --html experiments/technical-support/results/check.html
```

The [CI workflow](../../.github/workflows/ci.yml) checks each strategy independently. A drop greater than 0.02 in Recall, MRR or NDCG fails the check. Latency is advisory. Open `results/check.html` in this directory to investigate differences.

Losing one single-answer question costs **0.20 Recall@2**. That sensitivity makes this a quick regression check. Use the [larger retrieval study](../retrieval-strategies/README.md) to evaluate strategy choices across hundreds of questions.

---

**Read more:** [Retrieval Lab](../../README.md) · [Experiments (4)](../README.md) · [Retrieval strategies experiment](../retrieval-strategies/README.md)
