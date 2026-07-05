"""Webhook retry with exponential backoff.

Provides a configurable retry wrapper for webhook delivery that applies
exponential backoff with jitter on transient failures (connection errors,
5xx responses).  Intended to be used by ``orchestrator._notify_webhook``
or called directly with any ``httpx.AsyncClient`` POST.

Configuration knobs (all in seconds unless noted):
    max_retries  – maximum number of retry attempts after the initial
                   request (0 means "no retries").
    base_delay   – initial backoff delay before the first retry.
    max_delay    – upper bound on the delay between retries.

Retries are logged at ``WARNING`` level; the final failure (if all retries
are exhausted) is logged at ``ERROR`` level.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass
class RetryConfig:
    """Configuration for webhook retry behaviour."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0


def _compute_delay(attempt: int, cfg: RetryConfig) -> float:
    """Return the delay (in seconds) for the given *attempt* number.

    Uses exponential backoff with full jitter to avoid thundering-herd
    problems when many instances retry simultaneously.
    """
    exp = min(attempt, 31)  # guard against overflow
    delay = min(cfg.base_delay * (2 ** exp), cfg.max_delay)
    # Full jitter: random value in [0, delay]
    return random.uniform(0, delay)


def _is_retryable(status_code: int) -> bool:
    """Return True when an HTTP status warrants a retry."""
    # Retry on 5xx server errors and 429 (Too Many Requests).
    return status_code >= 500 or status_code == 429


async def send_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    cfg: RetryConfig | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """POST to *url* with exponential-backoff retries.

    Parameters
    ----------
    client:
        An ``httpx.AsyncClient`` (caller manages the lifetime).
    url:
        Webhook endpoint URL.
    cfg:
        Retry configuration.  Defaults to ``RetryConfig()``.
    **kwargs:
        Extra keyword arguments forwarded to ``client.post()``.

    Returns
    -------
    The successful ``httpx.Response``.

    Raises
    ------
    httpx.HTTPStatusError:
        Raised when all retries are exhausted on a retryable status code.
    httpx.RequestError:
        Raised on non-recoverable transport errors after all retries.
    """
    cfg = cfg or RetryConfig()

    last_exc: Exception | None = None

    for attempt in range(cfg.max_retries + 1):  # +1 for the initial attempt
        try:
            resp = await client.post(url, **kwargs)
            if resp.status_code < 400 or not _is_retryable(resp.status_code):
                return resp

            # Retryable 5xx / 429
            if attempt < cfg.max_retries:
                delay = _compute_delay(attempt, cfg)
                logger.warning(
                    "Webhook attempt %d/%d returned %s for %s; "
                    "retrying in %.2fs",
                    attempt + 1,
                    cfg.max_retries + 1,
                    resp.status_code,
                    url,
                    delay,
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "Webhook exhausted %d retries for %s; "
                    "final status=%s",
                    cfg.max_retries,
                    url,
                    resp.status_code,
                )
                resp.raise_for_status()

        except httpx.RequestError as exc:
            last_exc = exc
            if attempt < cfg.max_retries:
                delay = _compute_delay(attempt, cfg)
                logger.warning(
                    "Webhook attempt %d/%d failed for %s (%s); "
                    "retrying in %.2fs",
                    attempt + 1,
                    cfg.max_retries + 1,
                    url,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "Webhook exhausted %d retries for %s; "
                    "final error: %s",
                    cfg.max_retries,
                    url,
                    exc,
                )
                raise

    # Should never reach here, but satisfy type checker
    assert last_exc is not None
    raise last_exc
