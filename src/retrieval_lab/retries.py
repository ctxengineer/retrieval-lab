"""Bounded retries for idempotent downloads and opening database connections."""

from collections.abc import Callable
from http.client import IncompleteRead
from socket import EAI_AGAIN, gaierror
from urllib.error import HTTPError, URLError

from psycopg import OperationalError
from sqlalchemy.exc import DBAPIError
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_random_exponential

from retrieval_lab.errors import StorageError


def transient_download(error: BaseException) -> bool:
    if isinstance(error, HTTPError):
        return error.code in {408, 429, 500, 502, 503, 504}
    if isinstance(error, URLError):
        return isinstance(error.reason, BaseException) and transient_download(error.reason)
    if isinstance(error, gaierror):
        return error.errno == EAI_AGAIN
    return isinstance(error, (TimeoutError, ConnectionError, IncompleteRead))


def _transient_connection(error: BaseException) -> bool:
    if isinstance(error, DBAPIError):
        return error.orig is not None and _transient_connection(error.orig)
    if not isinstance(error, OperationalError):
        return False
    if error.sqlstate:
        return error.sqlstate in {"08001", "08006", "53300", "57P01", "57P02", "57P03"}
    # libpq may not supply SQLSTATE before a session exists. Fail closed on unknown errors.
    detail = str(error).lower()
    return any(
        message in detail
        for message in (
            "connection refused",
            "connection reset",
            "timeout expired",
            "timed out",
            "server closed the connection",
            "the database system is starting up",
            "temporary failure in name resolution",
        )
    )


def retry_io[T](operation: Callable[[], T], transient: Callable[[BaseException], bool]) -> T:
    return Retrying(
        retry=retry_if_exception(transient),
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(multiplier=0.5, max=2),
        reraise=True,
    )(operation)


def connect[T](open_connection: Callable[[], T]) -> T:
    try:
        return retry_io(open_connection, _transient_connection)
    except (DBAPIError, OperationalError) as exc:
        raise StorageError("Cannot connect to PostgreSQL.") from exc
