"""Enhanced stall detection with per-runner thresholds and recovery logic.

Provides configurable stall detection parameters that can differ between
runners (e.g. Claude Code vs Codex), plus a graceful-restart recovery
strategy instead of immediately killing a stalled process.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger("stokowski.enhanced_stall_detection")


# ── Threshold configuration ───────────────────────────────────────────────


@dataclass(frozen=True)
class StallThresholds:
    """Stall detection thresholds for a single runner."""

    # Time (seconds) of no output before declaring a stall.
    stall_timeout_s: float = 300.0
    # How often (seconds) the monitor checks for stalls.
    check_interval_s: float = 30.0
    # Maximum number of graceful restart attempts before giving up.
    max_recovery_attempts: int = 2
    # Delay (seconds) between detecting a stall and attempting recovery,
    # allowing transient pauses to self-resolve.
    grace_period_s: float = 10.0


# Built-in defaults for each runner type.
DEFAULT_THRESHOLDS: dict[str, StallThresholds] = {
    "claude": StallThresholds(
        stall_timeout_s=300.0,
        check_interval_s=30.0,
        max_recovery_attempts=2,
        grace_period_s=10.0,
    ),
    "codex": StallThresholds(
        stall_timeout_s=600.0,  # Codex tends to be slower
        check_interval_s=45.0,
        max_recovery_attempts=1,
        grace_period_s=15.0,
    ),
}


@dataclass
class StallConfig:
    """Top-level stall detection configuration.

    Allows per-runner overrides and custom thresholds keyed by runner name.
    """

    # Per-runner threshold map.  Runners not present fall back to
    # DEFAULT_THRESHOLDS.
    per_runner: dict[str, StallThresholds] = field(default_factory=dict)
    # Global default used when no per-runner entry matches.
    fallback: StallThresholds = field(
        default_factory=lambda: DEFAULT_THRESHOLDS["claude"]
    )

    def get_thresholds(self, runner_type: str) -> StallThresholds:
        """Return the StallThresholds applicable to *runner_type*."""
        return self.per_runner.get(
            runner_type,
            DEFAULT_THRESHOLDS.get(runner_type, self.fallback),
        )


# ── Recovery protocol ─────────────────────────────────────────────────────


class RecoveryStrategy(Protocol):
    """A callable that attempts to recover a stalled agent process."""

    async def __call__(
        self,
        proc: asyncio.subprocess.Process,
        runner_type: str,
        attempt: int,
    ) -> bool:
        """Attempt recovery. Returns True if recovery succeeded."""
        ...


async def default_recovery(
    proc: asyncio.subprocess.Process,
    runner_type: str,
    attempt: int,
) -> bool:
    """Graceful restart: send SIGTERM, wait, then restart."""
    logger.info(
        f"Attempting graceful restart (attempt {attempt + 1}) "
        f"for {runner_type} pid={proc.pid}"
    )
    try:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=15.0)
        except asyncio.TimeoutError:
            logger.warning(
                f"Process {proc.pid} did not exit after SIGTERM; sending SIGKILL"
            )
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        return True
    except Exception as exc:
        logger.error(f"Recovery failed for pid={proc.pid}: {exc}")
        try:
            proc.kill()
        except Exception:
            pass
        return False


# ── Stall monitor ──────────────────────────────────────────────────────────


@dataclass
class StallMonitorState:
    """Mutable state tracked by the monitor coroutine."""

    last_activity: float = 0.0
    stalled: bool = False
    recovery_attempts: int = 0
    stall_detected_at: float = 0.0


async def monitor_for_stall(
    proc: asyncio.subprocess.Process,
    runner_type: str,
    thresholds: StallThresholds,
    state: StallMonitorState,
    on_stall: asyncio.Event,
    recovery: RecoveryStrategy | None = None,
) -> None:
    """Watch a subprocess for stalls and optionally attempt recovery.

    Runs until *proc* exits or *recovery* exhausts its attempts.
    Sets *on_stall* when a stall is confirmed (after the grace period).
    """
    if recovery is None:
        recovery = default_recovery

    loop = asyncio.get_running_loop()
    state.last_activity = loop.time()

    check_interval = min(thresholds.check_interval_s, 30.0)

    while proc.returncode is None:
        await asyncio.sleep(check_interval)
        elapsed = loop.time() - state.last_activity

        # Stall threshold crossed
        if elapsed > thresholds.stall_timeout_s and not state.stalled:
            state.stalled = True
            state.stall_detected_at = loop.time()
            logger.warning(
                f"Stall detected for {runner_type} pid={proc.pid} "
                f"elapsed={elapsed:.0f}s"
            )

        # Grace period: wait before attempting recovery
        if (
            state.stalled
            and loop.time() - state.stall_detected_at >= thresholds.grace_period_s
            and state.recovery_attempts < thresholds.max_recovery_attempts
        ):
            recovery_attempt = state.recovery_attempts
            state.recovery_attempts += 1

            ok = await recovery(proc, runner_type, recovery_attempt)
            if not ok:
                logger.warning(
                    f"Recovery attempt {recovery_attempt + 1} failed for pid={proc.pid}; "
                    f"will retry if attempts remain"
                )

            # After recovery (success or failure), reset stall state so the monitor
            # watches for a fresh stall in the new process.
            state.stalled = False
            state.last_activity = loop.time()
            if ok:
                logger.info(
                    f"Recovery succeeded for {runner_type}; resuming monitor"
                )
                on_stall.set()
            # If recovery failed but we still have attempts, the loop continues
            # and will detect a new stall again.

        # Recovery exhausted — declare permanent stall
        if state.recovery_attempts >= thresholds.max_recovery_attempts:
            logger.error(
                f"All {state.recovery_attempts} recovery attempts exhausted for "
                f"{runner_type} pid={proc.pid}"
            )
            on_stall.set()
            break


# ── Legacy helper: convert ms thresholds to StallThresholds ───────────────


def from_ms(
    stall_timeout_ms: int,
    runner_type: str = "claude",
) -> StallThresholds:
    """Create StallThresholds from a legacy millisecond timeout value."""
    base = DEFAULT_THRESHOLDS.get(runner_type, DEFAULT_THRESHOLDS["claude"])
    return StallThresholds(
        stall_timeout_s=stall_timeout_ms / 1000.0,
        check_interval_s=base.check_interval_s,
        max_recovery_attempts=base.max_recovery_attempts,
        grace_period_s=base.grace_period_s,
    )


def build_config(
    runner_type: str,
    stall_timeout_ms: int | None = None,
    check_interval_ms: int | None = None,
    max_recovery_attempts: int | None = None,
    grace_period_ms: int | None = None,
) -> tuple[StallThresholds, StallConfig]:
    """Build a StallConfig with optional per-field overrides.

    Returns (thresholds, config) ready to pass to *monitor_for_stall*.
    """
    config = StallConfig()
    thresholds = config.get_thresholds(runner_type)

    overrides: dict[str, Any] = {}
    if stall_timeout_ms is not None:
        overrides["stall_timeout_s"] = stall_timeout_ms / 1000.0
    if check_interval_ms is not None:
        overrides["check_interval_s"] = check_interval_ms / 1000.0
    if max_recovery_attempts is not None:
        overrides["max_recovery_attempts"] = max_recovery_attempts
    if grace_period_ms is not None:
        overrides["grace_period_s"] = grace_period_ms / 1000.0

    if overrides:
        thresholds = StallThresholds(
            stall_timeout_s=overrides.get("stall_timeout_s", thresholds.stall_timeout_s),
            check_interval_s=overrides.get(
                "check_interval_s", thresholds.check_interval_s
            ),
            max_recovery_attempts=overrides.get(
                "max_recovery_attempts", thresholds.max_recovery_attempts
            ),
            grace_period_s=overrides.get(
                "grace_period_s", thresholds.grace_period_s
            ),
        )
        config.per_runner[runner_type] = thresholds

    return thresholds, config
