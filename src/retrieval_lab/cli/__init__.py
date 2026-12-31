"""Register the Retrieval Lab CLI without changing the public command names."""

import typer

from retrieval_lab import diagnostics, evidence, study
from retrieval_lab.cli import comparison, datasets, discovery, history, inspection, reports
from retrieval_lab.cli.experiments import index, pending, resume, run
from retrieval_lab.command import CommandGroup
from retrieval_lab.readiness import doctor

app = typer.Typer(
    cls=CommandGroup,
    rich_markup_mode=None,
    help="Start with init DIRECTORY, validate DIRECTORY, then run DIRECTORY. "
    "Local runs read documents directly. Only ingest replaces the workspace collection. "
    "Explore snapshot @ID, compare @ID --strategies bm25,vector or compare @ID#1 @ID#2.",
    no_args_is_help=True,
)


study.app.command("diagnose")(diagnostics.diagnose)
study.app.command("evidence")(evidence.evaluate)
app.add_typer(study.app, name="study", help="Reproduce the published two-collection study.")
app.command()(run)
app.command()(index)
app.command()(pending)
app.command()(resume)
app.command()(doctor)
app.command("replay", help="Replay an artifact reference or path with validated overrides.")(run)

dataset_app = typer.Typer(help="Cache public evaluation datasets.")
app.add_typer(dataset_app, name="datasets")

dataset_app.command()(datasets.download)
app.command()(datasets.ingest)
app.command()(datasets.init)
app.command()(datasets.validate)
app.command("benchmark", hidden=True)(reports.run_benchmark)
app.command()(history.history)
app.command("compare")(comparison.compare_runs)
app.command()(comparison.check)
app.command()(reports.report)
app.command("snapshot")(inspection.snapshot_command)
app.command()(inspection.get)
app.command("inspect")(inspection.inspect_query)
app.command()(history.verify)
app.command()(history.diff)
app.command()(history.lineage)
app.command()(history.summarize)
app.command("list")(discovery.discover)
app.command()(discovery.describe)
app.command()(discovery.schema)
