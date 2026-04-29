"""In-process retries for transient Gemini / Google API rate limits (429)."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _is_rate_limit_error(exc: BaseException) -> bool:
    try:
        from google.api_core import exceptions as google_exc

        if isinstance(exc, (google_exc.ResourceExhausted, google_exc.TooManyRequests)):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    if "429" in msg or "resource exhausted" in msg or "rate limit" in msg:
        return True
    if "503" in msg and "unavailable" in msg:
        return True
    if "high demand" in msg:
        return True
    if "quota" in msg and ("exceed" in msg or "exceeded" in msg):
        return True
    return False


def call_with_gemini_retry(
    fn: Callable[[], T],
    *,
    operation_name: str = "gemini_call",
    max_attempts: int = 8,
    base_delay_s: float = 2.0,
    max_delay_s: float = 120.0,
) -> T:
    """Run ``fn``; on rate-limit-like errors retry with exponential backoff and jitter."""
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except BaseException as e:
            last_exc = e
            if attempt >= max_attempts - 1 or not _is_rate_limit_error(e):
                raise
            delay = min(max_delay_s, base_delay_s * (2**attempt)) + random.uniform(0, 1.5)
            logger.warning(
                "%s rate_limited attempt=%s/%s sleeping_s=%.2f err=%s",
                operation_name,
                attempt + 1,
                max_attempts,
                delay,
                e,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc
