"""Shared stderr logging for ``credbl_ai_extract`` (API + standalone worker).

Uvicorn owns the root logger; we attach one handler to the package logger only.
"""

from __future__ import annotations

import contextvars
import logging
import os
import sys
from datetime import datetime, timezone

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "credbl_request_id", default=None
)


def _parse_level(name: str, default: str) -> int:
    v = os.getenv(name)
    if v is None or not str(v).strip():
        raw = default.strip().upper()
    else:
        raw = str(v).strip().upper()
    return getattr(logging, raw, logging.INFO)


def _log_format() -> str:
    return (os.getenv("CREDBL_LOG_FORMAT") or "text").strip().lower()


def _utc_iso_timestamp(record: logging.LogRecord) -> str:
    dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
    sec = dt.strftime("%Y-%m-%dT%H:%M:%S")
    ms = int(record.msecs)
    return f"{sec}.{ms:03d}Z"


class _TextFormatter(logging.Formatter):
    """Plain text with UTC ISO-8601 ``asctime``."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: A003
        return _utc_iso_timestamp(record)


class RequestIdFilter(logging.Filter):
    """Adds ``request_id`` to each record (HTTP) or ``-`` outside request scope."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        rid = request_id_var.get()
        if not hasattr(record, "request_id"):
            record.request_id = rid if rid else "-"
        return True


def _make_json_formatter() -> logging.Formatter:
    try:
        from pythonjsonlogger import jsonlogger
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "CREDBL_LOG_FORMAT=json requires the python-json-logger package."
        ) from e

    return jsonlogger.JsonFormatter(
        "%(request_id)s %(name)s %(levelname)s %(message)s",
        rename_fields={"levelname": "level", "name": "logger"},
        timestamp=True,
    )


def _make_text_formatter() -> logging.Formatter:
    return _TextFormatter(
        "%(request_id)s %(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _make_handler() -> logging.StreamHandler:
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.NOTSET)
    fmt = _log_format()
    if fmt == "json":
        handler.setFormatter(_make_json_formatter())
    else:
        handler.setFormatter(_make_text_formatter())
    handler.addFilter(RequestIdFilter())
    return handler


def configure_credbl_logging(*, worker_module: bool = False) -> None:
    """Attach an idempotent handler to ``credbl_ai_extract`` and apply env log levels.

    Call with ``worker_module=True`` from :func:`run_worker` so
    ``CREDBL_WORKER_LOG_LEVEL`` (or ``CREDBL_LOG_LEVEL`` fallback) applies to the
    worker logger even when the API already configured handlers.
    """
    pkg = logging.getLogger("credbl_ai_extract")
    if not pkg.handlers:
        pkg.addHandler(_make_handler())
        pkg.propagate = False

    pkg.setLevel(_parse_level("CREDBL_LOG_LEVEL", "INFO"))

    if worker_module:
        wl = logging.getLogger("credbl_ai_extract.backend.worker")
        wv = os.getenv("CREDBL_WORKER_LOG_LEVEL")
        if wv is not None and str(wv).strip():
            wl.setLevel(_parse_level("CREDBL_WORKER_LOG_LEVEL", "INFO"))
        else:
            wl.setLevel(pkg.level)
