"""Priority queue for Linear issues.

Provides a task queue that orders work by Linear issue priority,
with support for queue status monitoring.
"""

from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Any

from .models import Issue

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Linear priority constants
# ---------------------------------------------------------------------------
# Linear uses 0-4 scale:
#   0 = No priority
#   1 = Urgent
#   2 = High
#   3 = Medium
#   4 = Low
# Internally we invert so higher-priority items sort first (lower heapq value).

LINEAR_PRIORITY_NO_PRIORITY = 0
LINEAR_PRIORITY_URGENT = 1
LINEAR_PRIORITY_HIGH = 2
LINEAR_PRIORITY_MEDIUM = 3
LINEAR_PRIORITY_LOW = 4

# Friendly name mapping
LINEAR_PRIORITY_NAMES: dict[int, str] = {
    LINEAR_PRIORITY_NO_PRIORITY: "No Priority",
    LINEAR_PRIORITY_URGENT: "Urgent",
    LINEAR_PRIORITY_HIGH: "High",
    LINEAR_PRIORITY_MEDIUM: "Medium",
    LINEAR_PRIORITY_LOW: "Low",
}


class Priority(IntEnum):
    """Internal priority levels (lower value = dequeued first)."""

    CRITICAL = 0  # maps to Linear Urgent (1)
    HIGH = 1      # maps to Linear High (2)
    MEDIUM = 2    # maps to Linear Medium (3)
    LOW = 3       # maps to Linear Low (4)
    NO_PRIORITY = 4  # maps to Linear No Priority (0)


def linear_priority_to_internal(linear_priority: int | None) -> int:
    """Convert a Linear priority value to an internal sort weight.

    Linear: 0=none, 1=urgent, 2=high, 3=medium, 4=low
    Internal queue (heap): lower sorts first, so we invert.

    Returns an integer heap weight where urgent issues are dequeued first.
    """
    mapping: dict[int | None, int] = {
        LINEAR_PRIORITY_URGENT: Priority.CRITICAL,
        LINEAR_PRIORITY_HIGH: Priority.HIGH,
        LINEAR_PRIORITY_MEDIUM: Priority.MEDIUM,
        LINEAR_PRIORITY_LOW: Priority.LOW,
        LINEAR_PRIORITY_NO_PRIORITY: Priority.NO_PRIORITY,
        None: Priority.NO_PRIORITY,
    }
    if linear_priority in mapping:
        return mapping[linear_priority]
    return Priority.NO_PRIORITY


def priority_name(priority: int) -> str:
    """Return a human-readable name for an internal priority level."""
    names = {
        Priority.CRITICAL: "Critical",
        Priority.HIGH: "High",
        Priority.MEDIUM: "Medium",
        Priority.LOW: "Low",
        Priority.NO_PRIORITY: "No Priority",
    }
    return names.get(priority, "Unknown")


# ---------------------------------------------------------------------------
# Queue entry
# ---------------------------------------------------------------------------

@dataclass(order=True)
class QueueEntry:
    """A single item in the priority queue.

    Comparison is driven by (sort_priority, sequence_number) so that:
      - Higher-priority issues always come first
      - Within the same priority, earlier arrivals are served first (FIFO)
    """
    sort_priority: int
    sequence: int
    issue: Issue = field(compare=False)
    enqueued_at: float = field(default_factory=time.monotonic, compare=False)
    enqueued_at_dt: datetime | None = field(default_factory=datetime.now, compare=False)
    tags: list[str] = field(default_factory=list, compare=False)


# ---------------------------------------------------------------------------
# Queue status snapshot
# ---------------------------------------------------------------------------

@dataclass
class QueueStatus:
    """Point-in-time snapshot of the queue state."""
    size: int = 0
    priority_counts: dict[str, int] = field(default_factory=dict)
    oldest_entry_age_seconds: float | None = None
    newest_entry_age_seconds: float | None = None
    issue_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# PriorityQueue
# ---------------------------------------------------------------------------

class PriorityQueue:
    """Thread-unsafe priority queue for Linear issues.

    Wraps Python's heapq to provide:
      - Priority-ordered dequeuing based on Linear priority
      - Duplicate detection (by issue id)
      - O(1) membership checks
      - Queue status monitoring
    """

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self._heap: list[QueueEntry] = []
        self._known_ids: set[str] = set()
        self._sequence: int = 0
        self._total_enqueued: int = 0
        self._total_dequeued: int = 0

    # -- core operations ----------------------------------------------------

    def enqueue(self, issue: Issue, tags: list[str] | None = None) -> bool:
        """Add an issue to the queue. Returns False if already present."""
        if issue.id in self._known_ids:
            logger.debug(f"Issue {issue.identifier} already in queue, skipping")
            return False

        sort_priority = linear_priority_to_internal(issue.priority)
        entry = QueueEntry(
            sort_priority=sort_priority,
            sequence=self._sequence,
            issue=issue,
            tags=tags or [],
        )
        self._sequence += 1
        self._total_enqueued += 1
        heapq.heappush(self._heap, entry)
        self._known_ids.add(issue.id)
        logger.info(
            f"Enqueued {issue.identifier} (priority={priority_name(sort_priority)}, "
            f"tags={entry.tags})"
        )
        return True

    def dequeue(self) -> Issue | None:
        """Remove and return the highest-priority issue, or None if empty."""
        while self._heap:
            entry = heapq.heappop(self._heap)
            self._known_ids.discard(entry.issue.id)
            self._total_dequeued += 1
            logger.info(f"Dequeued {entry.issue.identifier}")
            return entry.issue
        return None

    def peek(self) -> Issue | None:
        """Return the highest-priority issue without removing it."""
        if self._heap:
            return self._heap[0].issue
        return None

    def remove(self, issue_id: str) -> bool:
        """Remove a specific issue by id. Returns True if found and removed."""
        if issue_id not in self._known_ids:
            return False

        # Lazy removal: mark the id as known-to-remove and rebuild
        self._known_ids.discard(issue_id)
        self._heap = [e for e in self._heap if e.issue.id != issue_id]
        heapq.heapify(self._heap)
        logger.info(f"Removed issue {issue_id} from queue")
        return True

    # -- inspection ---------------------------------------------------------

    def __contains__(self, issue_id: str) -> bool:
        return issue_id in self._known_ids

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def get_all(self) -> list[QueueEntry]:
        """Return all entries sorted by priority (does not mutate queue)."""
        return sorted(self._heap)

    def get_by_priority(self, priority: int) -> list[QueueEntry]:
        """Return entries matching a specific internal priority level."""
        return [e for e in self._heap if e.sort_priority == priority]

    # -- status monitoring --------------------------------------------------

    def status(self) -> QueueStatus:
        """Return a point-in-time status snapshot of the queue."""
        priority_counts: dict[str, int] = {}
        ages: list[float] = []

        for entry in self._heap:
            pname = priority_name(entry.sort_priority)
            priority_counts[pname] = priority_counts.get(pname, 0) + 1
            age = time.monotonic() - entry.enqueued_at
            ages.append(age)

        return QueueStatus(
            size=len(self._heap),
            priority_counts=priority_counts,
            oldest_entry_age_seconds=max(ages) if ages else None,
            newest_entry_age_seconds=min(ages) if ages else None,
            issue_ids=[e.issue.id for e in self._heap],
        )

    def summary(self) -> dict[str, Any]:
        """Return a human-readable summary dict for logging/dashboards."""
        st = self.status()
        return {
            "queue": self.name,
            "size": st.size,
            "total_enqueued": self._total_enqueued,
            "total_dequeued": self._total_dequeued,
            "in_flight": self._total_enqueued - self._total_dequeued - st.size,
            "priority_breakdown": st.priority_counts,
            "oldest_entry_age_sec": round(st.oldest_entry_age_seconds or 0, 2),
        }

    # -- bulk helpers -------------------------------------------------------

    def enqueue_many(self, issues: list[Issue]) -> int:
        """Enqueue multiple issues. Returns count of newly added items."""
        added = 0
        for issue in issues:
            if self.enqueue(issue):
                added += 1
        return added

    def drain(self) -> list[Issue]:
        """Remove and return all issues in priority order."""
        result: list[Issue] = []
        while (issue := self.dequeue()) is not None:
            result.append(issue)
        return result

    def clear(self) -> int:
        """Remove all items. Returns count of removed items."""
        count = len(self._heap)
        self._heap.clear()
        self._known_ids.clear()
        return count
