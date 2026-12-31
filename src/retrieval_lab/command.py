"""CLI transport. Keep errors off stdout, including argument parsing failures."""

import json
from typing import NoReturn

import typer
from psycopg import Error as PostgresError
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from typer._click.core import Context
from typer.core import TyperGroup

from retrieval_lab.errors import (
    ArtifactError,
    ConfigurationError,
    DatasetError,
    ModelLoadError,
    StorageError,
)
from retrieval_lab.ingestion import InvalidDataset

DATABASE_HINT = (
    "Check RETRIEVAL_LAB_DATABASE_URL or start the local database with "
    "'docker compose up --detach --wait db'."
)


def emit(data: object, machine: bool) -> None:
    typer.echo(json.dumps(data, allow_nan=False, indent=None if machine else 2))


def fail(machine: bool, code: str, reason: str, status: int, **details: object) -> NoReturn:
    payload = {"error": {"code": code, "message": reason, **details}}
    typer.echo(json.dumps(payload) if machine else f"Error: {reason}", err=True)
    raise typer.Exit(status)


class CommandGroup(TyperGroup):
    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        ctx.meta["machine"] = "--json" in args
        return super().parse_args(ctx, args)

    def invoke(self, ctx: Context) -> object:
        machine = bool(ctx.meta["machine"])
        try:
            return super().invoke(ctx)
        except typer.TyperException as exc:
            if not machine:
                raise
            fail(True, "INVALID_ARGUMENT", str(exc), 2)
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_context=False, include_input=False)
            fail(machine, "INVALID_CONFIGURATION", errors[0]["msg"], 2, fields=errors)
        except typer.Exit:
            raise
        except RuntimeError as exc:
            fail(machine, "EXECUTION_FAILED", str(exc), 1)
        except InvalidDataset as exc:
            fail(machine, "INVALID_DATASET", str(exc), 1, **exc.issues.payload())
        except ConfigurationError as exc:
            fail(machine, "INVALID_CONFIGURATION", str(exc), 2)
        except DatasetError as exc:
            fail(machine, "INVALID_DATASET", str(exc), 1)
        except ArtifactError as exc:
            fail(machine, "ARTIFACT_ERROR", str(exc), 1)
        except ModelLoadError as exc:
            fail(machine, "MODEL_LOAD_FAILED", str(exc), 1)
        except StorageError as exc:
            fail(machine, "DATABASE_ERROR", f"{exc} {DATABASE_HINT}", 1)
        except (ValueError, OSError) as exc:
            fail(machine, "INVALID_INPUT", str(exc), 1)
        except (SQLAlchemyError, PostgresError):
            fail(
                machine,
                "DATABASE_ERROR",
                DATABASE_HINT,
                1,
            )
