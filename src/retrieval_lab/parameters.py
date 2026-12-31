"""Expose CLI spellings and examples alongside the actual procedure constraints."""

from difflib import get_close_matches
from typing import NamedTuple

from retrieval_lab.experiments import Procedure
from retrieval_lab.indexing import IndexProcedure
from retrieval_lab.models import BenchmarkParameters


class Parameter(NamedTuple):
    description: str
    example: str
    unit: str | None = None


STRATEGIES = {
    "bm25": "Rank chunks by BM25 lexical match. Keep the best chunk per document.",
    "vector": "Embed the query and rank documents by exact cosine similarity to their best chunk.",
    "hybrid": (
        "Take up to candidate_count documents each from BM25 and vector. "
        "Sum 1 / (rrf_k + rank) over sources for each document and keep the top_k."
    ),
    "rerank": (
        "Fuse BM25 and vector as in hybrid. Rescore the first rerank_count fused documents "
        "with a cross-encoder using one representative chunk per document. Keep the top_k."
    ),
}

_TIMING = (
    " of measured search latency in milliseconds, including query encoding where used. "
    "Excludes warm-up, index building, model loading and relevance scoring."
)
METRICS = {
    "recall": "Mean fraction of each query's positive labels retrieved in the top_k.",
    "mrr": "Mean reciprocal rank of the first positive result in the top_k. Misses score zero.",
    "ndcg": (
        "Mean normalized discounted cumulative gain at top_k. Divide the sum of relevance "
        "grades discounted by log2(rank + 1) by the ideal discounted sum for each query."
    ),
    "hit_at_1": "Count of queries with a positive result at rank 1.",
    "hit_at_k": "Count of queries with any positive result in the top_k, counting each query once.",
    "confidence_95": (
        "Per-metric 2.5th and 97.5th percentiles from resampling queries with replacement. "
        "Comparisons resample paired query differences."
    ),
    "p50_ms": "Median" + _TIMING,
    "p95_ms": "Nearest-rank 95th percentile" + _TIMING,
    "ann_recall": "Index benchmark mean fraction of exact top-k neighbors recovered.",
    "qps": "Index benchmark queries completed per second across all clients.",
}

PARAMETERS = {
    "dataset": Parameter(
        "BEIR collection and split, experiment directory or JSONL path.", "scifact:train"
    ),
    "documents": Parameter("Literal JSONL corpus or document directory.", "documents.jsonl"),
    "name": Parameter("Run name, suffixed by a one-based number in a sweep.", "window"),
    "strategies": Parameter("Comma-separated retrieval strategies.", "bm25,hybrid"),
    "query_limit": Parameter("Reproducible sample shared by all configurations.", "100", "queries"),
    "top_k": Parameter("Cutoff used to evaluate ranked documents.", "5,10", "documents"),
    "chunking": Parameter("Boundary rule used to split each document.", "fixed,recursive"),
    "chunk_size": Parameter("Maximum words per chunk, greater than overlap.", "128,256", "words"),
    "overlap": Parameter(
        "Words shared by adjacent windows, less than chunk-size.", "0,32", "words"
    ),
    "candidate_count": Parameter(
        "Hits per fusion source, at least top-k for hybrid or rerank.", "50,100", "documents"
    ),
    "rerank_count": Parameter(
        "Fused hits to rescore, between top-k and candidate-count.", "10,30", "documents"
    ),
    "rrf_k": Parameter("Reciprocal rank fusion constant for hybrid and rerank.", "10,60"),
    "bm25_k1": Parameter("BM25 term frequency saturation.", "1.2,1.5"),
    "bm25_b": Parameter("BM25 document length normalization.", "0.5,0.75"),
    "seed": Parameter("Random seed. Query sampling uses the base seed across a grid.", "42,43"),
    "bootstrap_samples": Parameter("Resamples for confidence intervals.", "1000,2000", "samples"),
    "hourly_usd": Parameter("Estimated compute cost per elapsed hour.", "1,2", "USD/hour"),
    "embedding_usd_per_million": Parameter(
        "Cost per million newly encoded tokens.", "0.02,0.1", "USD/million tokens"
    ),
    "rows": Parameter("Synthetic vectors in the index.", "100000", "vectors"),
    "queries": Parameter("Index workload size, at least the number of clients.", "100", "queries"),
    "clients": Parameter("Concurrent index benchmark clients.", "4", "clients"),
    "skip_hnsw": Parameter("Omit HNSW from the index benchmark.", ""),
}


def names() -> list[str]:
    return [key.replace("_", "-") for key in PARAMETERS]


def describe(name: str) -> dict[str, object]:
    key = name.removeprefix("--").replace("-", "_")
    if key in STRATEGIES:
        return {"name": key, "kind": "strategy", "description": STRATEGIES[key]}
    if key in METRICS:
        return {"name": key, "kind": "metric", "description": METRICS[key]}
    if key not in PARAMETERS:
        matches = get_close_matches(key, [*PARAMETERS, *METRICS, *STRATEGIES], n=1)
        hint = f" Try {matches[0].replace('_', '-')}." if matches else ""
        raise ValueError(f"Unknown parameter {name!r}.{hint} See 'retrieval-lab list parameters'.")
    info = PARAMETERS[key]
    models = [model for model in (Procedure, IndexProcedure) if key in model.model_fields]
    field = models[0].model_fields[key]
    schema = models[0].model_json_schema()["properties"][key]
    flag = key.replace("_", "-")
    sweepable = key in BenchmarkParameters.model_fields
    value = info.example.split(",")[0] if sweepable else info.example
    example = value if key == "dataset" else f"--{flag} {value}".rstrip()
    result: dict[str, object] = {
        "name": flag,
        "field": key,
        "commands": [model.model_fields["command"].default for model in models],
        "description": info.description,
        "unit": info.unit,
        "sweepable": sweepable,
        "required": field.is_required(),
        "example": example,
    }
    if not field.is_required():
        result["default"] = field.get_default(call_default_factory=True)
    if sweepable:
        result["sweep_example"] = f"--sweep {flag}={info.example}"
    constraints = schema["anyOf"][0] if "anyOf" in schema else schema
    result.update({k: v for k, v in constraints.items() if k not in {"title", "default"}})
    return result
