"""Run experiments from Python and share results without a server.

Run a YAML experiment against the configured PostgreSQL workspace. Each returned
item represents one configuration, which can contain multiple strategies.

    from pathlib import Path
    from retrieval_lab import sdk

    runs = sdk.run("experiments/technical-support/chunking.yaml")
    changes = sdk.compare(runs[0], runs[1])
    Path("report.html").write_text(sdk.export(runs), encoding="utf-8")

Rendering previously exported JSON needs neither PostgreSQL nor model inference.

    runs = sdk.load("benchmark.json")
    summary = sdk.export(runs, "markdown", title="Retrieval results")
"""

from pathlib import Path

from pydantic import TypeAdapter

from retrieval_lab.context import ContextEvaluator, EvidenceSpan
from retrieval_lab.experiments import Experiment, load_experiment, run_experiment
from retrieval_lab.exports import Result, export
from retrieval_lab.regression import Thresholds, check
from retrieval_lab.statistics import compare

__all__ = [
    "ContextEvaluator",
    "EvidenceSpan",
    "Experiment",
    "Thresholds",
    "check",
    "compare",
    "export",
    "load",
    "run",
]


def run(experiment: Experiment | str | Path) -> list[Result]:
    """Run one definition or a parameter sweep. YAML paths resolve beside the YAML file."""
    spec = experiment if isinstance(experiment, Experiment) else load_experiment(Path(experiment))
    return run_experiment(spec, spec.configurations())


def load(path: str | Path) -> list[Result]:
    """Read a single result, a strategy comparison or a sweep from a JSON file."""
    data = Path(path).read_bytes()
    if data.lstrip().startswith(b"["):
        results = TypeAdapter(list[Result]).validate_json(data)
        if not results:
            raise ValueError("The sweep contains no runs")
        return results
    return [TypeAdapter(Result).validate_json(data)]
