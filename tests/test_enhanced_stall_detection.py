"""Tests for enhanced_stall_detection module."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from stokowski.enhanced_stall_detection import (
    StallConfig,
    StallMonitorState,
    StallThresholds,
    build_config,
    default_recovery,
    from_ms,
    monitor_for_stall,
)


# ── StallThresholds ──────────────────────────────────────────────────────


class TestStallThresholds:
    def test_default_values(self):
        t = StallThresholds()
        assert t.stall_timeout_s == 300.0
        assert t.check_interval_s == 30.0
        assert t.max_recovery_attempts == 2
        assert t.grace_period_s == 10.0

    def test_frozen(self):
        t = StallThresholds()
        with pytest.raises(dataclasses.FrozenInstanceError):
            t.stall_timeout_s = 100.0


# ── StallConfig ──────────────────────────────────────────────────────────


class TestStallConfig:
    def test_default_fallback_is_claude(self):
        config = StallConfig()
        t = config.get_thresholds("unknown")
        assert t.stall_timeout_s == 300.0

    def test_per_runner_override(self):
        config = StallConfig(
            per_runner={
                "codex": StallThresholds(stall_timeout_s=600.0),
            }
        )
        codex = config.get_thresholds("codex")
        assert codex.stall_timeout_s == 600.0
        # Unknown runner falls back
        unknown = config.get_thresholds("unknown")
        assert unknown.stall_timeout_s == 300.0

    def test_builtin_defaults(self):
        from stokowski.enhanced_stall_detection import DEFAULT_THRESHOLDS

        claude = DEFAULT_THRESHOLDS["claude"]
        codex = DEFAULT_THRESHOLDS["codex"]
        # Codex should be more lenient
        assert codex.stall_timeout_s > claude.stall_timeout_s
        assert codex.max_recovery_attempts <= claude.max_recovery_attempts


# ── from_ms helper ───────────────────────────────────────────────────────


class TestFromMs:
    def test_converts_ms_to_s(self):
        t = from_ms(600_000, "claude")
        assert t.stall_timeout_s == 600.0
        # Other fields should come from defaults
        assert t.max_recovery_attempts == 2

    def test_codex_defaults(self):
        t = from_ms(300_000, "codex")
        assert t.stall_timeout_s == 300.0
        assert t.max_recovery_attempts == 1


# ── build_config ─────────────────────────────────────────────────────────


class TestBuildConfig:
    def test_no_overrides(self):
        thresholds, config = build_config("claude")
        assert thresholds.stall_timeout_s == 300.0
        assert thresholds.max_recovery_attempts == 2

    def test_stall_timeout_override(self):
        thresholds, config = build_config("claude", stall_timeout_ms=120_000)
        assert thresholds.stall_timeout_s == 120.0

    def test_multiple_overrides(self):
        thresholds, config = build_config(
            "codex",
            stall_timeout_ms=900_000,
            max_recovery_attempts=3,
            grace_period_ms=20_000,
        )
        assert thresholds.stall_timeout_s == 900.0
        assert thresholds.max_recovery_attempts == 3
        assert thresholds.grace_period_s == 20.0

    def test_per_runner_stored(self):
        thresholds, config = build_config("claude", stall_timeout_ms=50_000)
        stored = config.get_thresholds("claude")
        assert stored.stall_timeout_s == 50.0


# ── default_recovery ─────────────────────────────────────────────────────


class TestDefaultRecovery:
    @pytest.mark.asyncio
    async def test_terminate_succeeds(self):
        proc = MagicMock()
        proc.pid = 12345
        proc.terminate = MagicMock()
        proc.wait = AsyncMock(return_value=0)

        result = await default_recovery(proc, "claude", 0)
        proc.terminate.assert_called_once()
        assert result is True

    @pytest.mark.asyncio
    async def test_escalates_to_kill_on_timeout(self):
        async def slow_wait():
            await asyncio.sleep(999)

        proc = MagicMock()
        proc.pid = 12345
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock(side_effect=[asyncio.TimeoutError(), None])

        result = await default_recovery(proc, "claude", 0)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        assert result is True

    @pytest.mark.asyncio
    async def test_handles_exception(self):
        proc = MagicMock()
        proc.pid = 12345
        proc.terminate = MagicMock(side_effect=OSError("boom"))
        proc.kill = MagicMock()

        result = await default_recovery(proc, "claude", 0)
        assert result is False


# ── StallMonitorState ────────────────────────────────────────────────────


class TestStallMonitorState:
    def test_initial_state(self):
        state = StallMonitorState()
        assert state.last_activity == 0.0
        assert state.stalled is False
        assert state.recovery_attempts == 0
        assert state.stall_detected_at == 0.0


# ── monitor_for_stall integration ────────────────────────────────────────


class TestMonitorForStall:
    @pytest.mark.asyncio
    async def test_no_stall_when_process_exits_quickly(self):
        """Process exits before stall threshold — monitor completes."""
        proc = MagicMock()
        proc.pid = 99999
        proc.returncode = None

        async def fast_exit():
            await asyncio.sleep(0.05)
            proc.returncode = 0

        asyncio.create_task(fast_exit())

        thresholds = StallThresholds(
            stall_timeout_s=10.0,
            check_interval_s=0.05,
            max_recovery_attempts=2,
            grace_period_s=1.0,
        )
        state = StallMonitorState()
        event = asyncio.Event()

        await monitor_for_stall(proc, "claude", thresholds, state, event)

        assert state.stalled is False
        assert event.is_set() is False

    @pytest.mark.asyncio
    async def test_stall_triggers_recovery(self):
        """Stall is detected and recovery is attempted."""
        proc = MagicMock()
        proc.pid = 99999
        proc.returncode = None

        recovery_calls = []

        async def mock_recovery(p, runner, attempt):
            recovery_calls.append((runner, attempt))
            # After recovery succeeds, simulate process exit
            await asyncio.sleep(0.05)
            proc.returncode = 0
            return True

        thresholds = StallThresholds(
            stall_timeout_s=0.1,
            check_interval_s=0.05,
            max_recovery_attempts=1,
            grace_period_s=0.01,
        )
        state = StallMonitorState()
        event = asyncio.Event()

        await monitor_for_stall(
            proc, "codex", thresholds, state, event, recovery=mock_recovery
        )

        assert state.stalled is False  # reset after successful recovery
        assert len(recovery_calls) == 1
        assert recovery_calls[0][0] == "codex"
        assert event.is_set() is True

    @pytest.mark.asyncio
    async def test_recovery_exhausted(self):
        """All recovery attempts fail — monitor gives up."""
        proc = MagicMock()
        proc.pid = 99999
        proc.returncode = None

        async def mock_fail(p, runner, attempt):
            return False

        thresholds = StallThresholds(
            stall_timeout_s=0.1,
            check_interval_s=0.05,
            max_recovery_attempts=2,
            grace_period_s=0.01,
        )
        state = StallMonitorState()
        event = asyncio.Event()

        await monitor_for_stall(
            proc, "claude", thresholds, state, event, recovery=mock_fail
        )

        # Recovery attempts exhausted
        assert state.recovery_attempts == 2
        assert event.is_set() is True
