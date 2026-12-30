"""Optional progress events. Callers decide where and how often to display them."""

from collections.abc import Callable

type Progress = Callable[[str, int, int], None]


def silent(stage: str, completed: int, total: int) -> None:
    pass
