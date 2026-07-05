"""Tests for stokowski.webhook_retry."""

from __future__ import annotations

import asyncio
import random
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from stokowski.webhook_retry import (
    RetryConfig,
    _compute_delay,
    _is_retryable,
    send_with_retry,
)


# ── _compute_delay ──────────────────────────────────────────────────────────


class TestComputeDelay:
    def test_attempt_zero(self):
        cfg = RetryConfig(base_delay=1.0, max_delay=60.0)
        # attempt 0 → base_delay * 2^0 = 1.0, jitter in [0, 1.0]
        delay = _compute_delay(0, cfg)
        assert 0 <= delay <= 1.0

    def test_attempt_one(self):
        cfg = RetryConfig(base_delay=1.0, max_delay=60.0)
        # attempt 1 → base_delay * 2^1 = 2.0
        delay = _compute_delay(1, cfg)
        assert 0 <= delay <= 2.0

    def test_attempt_three(self):
        cfg = RetryConfig(base_delay=1.0, max_delay=60.0)
        # attempt 3 → base_delay * 2^3 = 8.0
        delay = _compute_delay(3, cfg)
        assert 0 <= delay <= 8.0

    def test_respects_max_delay(self):
        cfg = RetryConfig(base_delay=1.0, max_delay=5.0)
        # attempt 10 → base_delay * 2^10 = 1024, but capped at max_delay=5.0
        delay = _compute_delay(10, cfg)
        assert 0 <= delay <= 5.0

    def test_zero_base_delay(self):
        cfg = RetryConfig(base_delay=0.0, max_delay=60.0)
        delay = _compute_delay(5, cfg)
        assert delay == 0.0


# ── _is_retryable ───────────────────────────────────────────────────────────


class TestIsRetryable:
    @pytest.mark.parametrize("code", [500, 502, 503, 504])
    def test_5xx_is_retryable(self, code):
        assert _is_retryable(code) is True

    def test_429_is_retryable(self):
        assert _is_retryable(429) is True

    @pytest.mark.parametrize("code", [200, 201, 202, 301, 400, 401, 403, 404])
    def test_non_retryable(self, code):
        assert _is_retryable(code) is False


# ── send_with_retry ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
class TestSendWithRetry:
    async def test_immediate_success(self):
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200

        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(return_value=resp)

        result = await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=2))
        assert result is resp
        client.post.assert_called_once()

    async def test_retries_on_500_then_succeeds(self):
        fail_resp = MagicMock(spec=httpx.Response)
        fail_resp.status_code = 500
        ok_resp = MagicMock(spec=httpx.Response)
        ok_resp.status_code = 200

        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(side_effect=[fail_resp, ok_resp])

        with patch("stokowski.webhook_retry.asyncio.sleep", new_callable=AsyncMock):
            result = await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=2, base_delay=0.0))

        assert result is ok_resp
        assert client.post.call_count == 2

    async def test_exhausts_retries_on_503(self):
        fail_resp = MagicMock(spec=httpx.Response)
        fail_resp.status_code = 503
        fail_resp.request = MagicMock(spec=httpx.Request)
        fail_resp.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError("Server Error", request=MagicMock(), response=fail_resp)
        )

        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(return_value=fail_resp)

        with patch("stokowski.webhook_retry.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(httpx.HTTPStatusError):
                await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=1, base_delay=0.0))

        # initial + 1 retry = 2 calls
        assert client.post.call_count == 2

    async def test_retries_on_connection_error_then_succeeds(self):
        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(
            side_effect=[
                httpx.ConnectError("Connection refused"),
                MagicMock(spec=httpx.Response, status_code=200),
            ]
        )

        with patch("stokowski.webhook_retry.asyncio.sleep", new_callable=AsyncMock):
            result = await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=2, base_delay=0.0))

        assert result.status_code == 200
        assert client.post.call_count == 2

    async def test_no_retries_when_max_retries_zero(self):
        fail_resp = MagicMock(spec=httpx.Response)
        fail_resp.status_code = 500
        fail_resp.request = MagicMock(spec=httpx.Request)
        fail_resp.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError("Server Error", request=MagicMock(), response=fail_resp)
        )

        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(return_value=fail_resp)

        with pytest.raises(httpx.HTTPStatusError):
            await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=0, base_delay=0.0))

        client.post.assert_called_once()

    async def test_429_retried(self):
        rate_limit_resp = MagicMock(spec=httpx.Response)
        rate_limit_resp.status_code = 429
        ok_resp = MagicMock(spec=httpx.Response)
        ok_resp.status_code = 202

        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(side_effect=[rate_limit_resp, ok_resp])

        with patch("stokowski.webhook_retry.asyncio.sleep", new_callable=AsyncMock):
            result = await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=2, base_delay=0.0))

        assert result.status_code == 202
        assert client.post.call_count == 2

    async def test_404_not_retried(self):
        not_found = MagicMock(spec=httpx.Response)
        not_found.status_code = 404

        client = AsyncMock(spec=httpx.AsyncClient)
        client.post = AsyncMock(return_value=not_found)

        # 404 is not retryable, so it should return immediately
        result = await send_with_retry(client, "http://example.com/hook", cfg=RetryConfig(max_retries=3, base_delay=0.0))
        assert result.status_code == 404
        client.post.assert_called_once()


# ── RetryConfig defaults ────────────────────────────────────────────────────


class TestRetryConfig:
    def test_defaults(self):
        cfg = RetryConfig()
        assert cfg.max_retries == 3
        assert cfg.base_delay == 1.0
        assert cfg.max_delay == 60.0

    def test_custom_values(self):
        cfg = RetryConfig(max_retries=5, base_delay=0.5, max_delay=30.0)
        assert cfg.max_retries == 5
        assert cfg.base_delay == 0.5
        assert cfg.max_delay == 30.0
