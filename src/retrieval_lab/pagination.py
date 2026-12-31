"""One explicit paging contract for bounded CLI observations."""

from dataclasses import dataclass
from typing import Annotated, TypedDict

import typer

Limit = Annotated[int | None, typer.Option(min=1, help="Maximum rows in this page.")]
Offset = Annotated[int, typer.Option(min=0, help="Skip this many matching rows.")]
AllRows = Annotated[bool, typer.Option("--all", help="Return every matching row.")]
Count = Annotated[bool, typer.Option("--count", help="Return only the total before pagination.")]


class PagePayload[T](TypedDict):
    total: int
    returned: int
    offset: int
    limit: int
    has_more: bool
    items: list[T]


@dataclass(frozen=True)
class Page[T]:
    items: list[T]
    total: int
    offset: int
    limit: int

    def payload(self) -> PagePayload[T]:
        return {
            "total": self.total,
            "returned": len(self.items),
            "offset": self.offset,
            "limit": self.limit,
            "has_more": self.offset + len(self.items) < self.total,
            "items": self.items,
        }

    def caption(self) -> str:
        end = self.offset + len(self.items)
        if not self.items:
            return f"0 of {self.total} rows (offset {self.offset})"
        suffix = f" · next --offset {end}" if end < self.total else ""
        return f"{self.offset + 1}-{end} of {self.total}{suffix}"


def page_size(
    total: int,
    limit: int | None,
    offset: int,
    all_rows: bool,
    count: bool,
    *,
    default: int,
) -> int:
    if (all_rows or count) and (limit is not None or offset or (all_rows and count)):
        raise typer.BadParameter("Use --count or --all alone, or choose --limit and --offset")
    if count:
        typer.echo(total)
        raise typer.Exit()
    return total if all_rows else limit or default


def paginate[T](
    items: list[T],
    limit: int | None,
    offset: int,
    all_rows: bool,
    count: bool,
    *,
    default: int = 10,
) -> Page[T]:
    size = page_size(len(items), limit, offset, all_rows, count, default=default)
    return Page(items[offset : offset + size], len(items), offset, size)
