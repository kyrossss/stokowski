"""Tests for the priority queue module."""

from __future__ import annotations

import time

import pytest

from stokowski.models import Issue
from stokowski.priority_queue import (
    Priority,
    PriorityQueue,
    QueueEntry,
    QueueStatus,
    linear_priority_to_internal,
    priority_name,
    LINEAR_PRIORITY_URGENT,
    LINEAR_PRIORITY_HIGH,
    LINEAR_PRIORITY_MEDIUM,
    LINEAR_PRIORITY_LOW,
    LINEAR_PRIORITY_NO_PRIORITY,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_issue(
    identifier: str = "TEST-1",
    priority: int | None = None,
    state: str = "Todo",
) -> Issue:
    return Issue(
        id=f"id-{identifier}",
        identifier=identifier,
        title=f"Issue {identifier}",
        priority=priority,
        state=state,
    )


# ---------------------------------------------------------------------------
# Priority mapping tests
# ---------------------------------------------------------------------------

class TestPriorityMapping:
    def test_urgent_maps_to_critical(self):
        assert linear_priority_to_internal(LINEAR_PRIORITY_URGENT) == Priority.CRITICAL

    def test_high_maps_to_high(self):
        assert linear_priority_to_internal(LINEAR_PRIORITY_HIGH) == Priority.HIGH

    def test_medium_maps_to_medium(self):
        assert linear_priority_to_internal(LINEAR_PRIORITY_MEDIUM) == Priority.MEDIUM

    def test_low_maps_to_low(self):
        assert linear_priority_to_internal(LINEAR_PRIORITY_LOW) == Priority.LOW

    def test_no_priority_maps_to_no_priority(self):
        assert linear_priority_to_internal(LINEAR_PRIORITY_NO_PRIORITY) == Priority.NO_PRIORITY

    def test_none_maps_to_no_priority(self):
        assert linear_priority_to_internal(None) == Priority.NO_PRIORITY

    def test_unknown_value_defaults_to_no_priority(self):
        assert linear_priority_to_internal(99) == Priority.NO_PRIORITY

    def test_priority_names(self):
        assert priority_name(Priority.CRITICAL) == "Critical"
        assert priority_name(Priority.HIGH) == "High"
        assert priority_name(Priority.MEDIUM) == "Medium"
        assert priority_name(Priority.LOW) == "Low"
        assert priority_name(Priority.NO_PRIORITY) == "No Priority"
        assert priority_name(999) == "Unknown"


# ---------------------------------------------------------------------------
# PriorityQueue tests
# ---------------------------------------------------------------------------

class TestPriorityQueue:
    def test_empty_queue(self):
        q = PriorityQueue()
        assert len(q) == 0
        assert not q
        assert q.dequeue() is None
        assert q.peek() is None

    def test_enqueue_and_dequeue_single(self):
        q = PriorityQueue()
        issue = _make_issue("TEST-1", priority=LINEAR_PRIORITY_HIGH)
        assert q.enqueue(issue) is True
        assert len(q) == 1
        assert issue.id in q
        assert q.dequeue() is issue
        assert len(q) == 0
        assert issue.id not in q

    def test_duplicate_rejected(self):
        q = PriorityQueue()
        issue = _make_issue("TEST-1", priority=2)
        assert q.enqueue(issue) is True
        assert q.enqueue(issue) is False
        assert len(q) == 1

    def test_priority_ordering(self):
        """Higher Linear priority should dequeue first."""
        q = PriorityQueue()
        low = _make_issue("LOW-1", priority=LINEAR_PRIORITY_LOW)
        medium = _make_issue("MED-1", priority=LINEAR_PRIORITY_MEDIUM)
        urgent = _make_issue("URG-1", priority=LINEAR_PRIORITY_URGENT)
        high = _make_issue("HIGH-1", priority=LINEAR_PRIORITY_HIGH)

        # Enqueue in random order
        q.enqueue(low)
        q.enqueue(urgent)
        q.enqueue(medium)
        q.enqueue(high)

        assert q.dequeue() is urgent
        assert q.dequeue() is high
        assert q.dequeue() is medium
        assert q.dequeue() is low

    def test_fifo_within_same_priority(self):
        """Same-priority items should dequeue in arrival order."""
        q = PriorityQueue()
        a = _make_issue("A-1", priority=LINEAR_PRIORITY_HIGH)
        b = _make_issue("B-1", priority=LINEAR_PRIORITY_HIGH)
        c = _make_issue("C-1", priority=LINEAR_PRIORITY_HIGH)

        q.enqueue(a)
        q.enqueue(b)
        q.enqueue(c)

        assert q.dequeue() is a
        assert q.dequeue() is b
        assert q.dequeue() is c

    def test_remove_by_id(self):
        q = PriorityQueue()
        a = _make_issue("A-1", priority=2)
        b = _make_issue("B-1", priority=3)
        q.enqueue(a)
        q.enqueue(b)

        assert q.remove(a.id) is True
        assert a.id not in q
        assert b.id in q
        assert len(q) == 1
        assert q.dequeue() is b

    def test_remove_nonexistent(self):
        q = PriorityQueue()
        assert q.remove("nonexistent-id") is False

    def test_peek_does_not_remove(self):
        q = PriorityQueue()
        issue = _make_issue("TEST-1", priority=1)
        q.enqueue(issue)
        assert q.peek() is issue
        assert len(q) == 1

    def test_get_all_sorted(self):
        q = PriorityQueue()
        low = _make_issue("L-1", priority=LINEAR_PRIORITY_LOW)
        urgent = _make_issue("U-1", priority=LINEAR_PRIORITY_URGENT)
        q.enqueue(low)
        q.enqueue(urgent)

        entries = q.get_all()
        assert len(entries) == 2
        assert entries[0].issue is urgent
        assert entries[1].issue is low

    def test_get_by_priority(self):
        q = PriorityQueue()
        q.enqueue(_make_issue("A-1", priority=LINEAR_PRIORITY_HIGH))
        q.enqueue(_make_issue("B-1", priority=LINEAR_PRIORITY_LOW))
        q.enqueue(_make_issue("C-1", priority=LINEAR_PRIORITY_HIGH))

        high_entries = q.get_by_priority(Priority.HIGH)
        assert len(high_entries) == 2

    def test_enqueue_many(self):
        q = PriorityQueue()
        issues = [
            _make_issue(f"TEST-{i}", priority=i % 5 + 1)
            for i in range(10)
        ]
        added = q.enqueue_many(issues)
        assert added == 10
        assert len(q) == 10

    def test_enqueue_many_with_duplicates(self):
        q = PriorityQueue()
        issue = _make_issue("DUP-1", priority=2)
        assert q.enqueue_many([issue, issue, issue]) == 1

    def test_drain(self):
        q = PriorityQueue()
        q.enqueue(_make_issue("A-1", priority=4))
        q.enqueue(_make_issue("B-1", priority=1))
        q.enqueue(_make_issue("C-1", priority=2))

        result = q.drain()
        assert len(result) == 3
        assert result[0].identifier == "B-1"  # highest priority
        assert result[1].identifier == "C-1"
        assert result[2].identifier == "A-1"
        assert len(q) == 0

    def test_clear(self):
        q = PriorityQueue()
        q.enqueue(_make_issue("A-1"))
        q.enqueue(_make_issue("B-1"))
        count = q.clear()
        assert count == 2
        assert len(q) == 0

    def test_tags(self):
        q = PriorityQueue()
        issue = _make_issue("TAG-1", priority=2)
        q.enqueue(issue, tags=["blocked", "needs-review"])
        entries = q.get_all()
        assert entries[0].tags == ["blocked", "needs-review"]

    def test_summary(self):
        q = PriorityQueue()
        q.enqueue(_make_issue("A-1", priority=LINEAR_PRIORITY_URGENT))
        q.enqueue(_make_issue("B-1", priority=LINEAR_PRIORITY_LOW))
        q.dequeue()  # remove urgent

        summary = q.summary()
        assert summary["queue"] == "default"
        assert summary["size"] == 1
        assert summary["total_enqueued"] == 2
        assert summary["total_dequeued"] == 1
        assert "Low" in summary["priority_breakdown"]

    def test_status(self):
        q = PriorityQueue()
        issue = _make_issue("S-1", priority=2)
        q.enqueue(issue)
        time.sleep(0.01)

        status = q.status()
        assert isinstance(status, QueueStatus)
        assert status.size == 1
        assert status.oldest_entry_age_seconds is not None
        assert status.newest_entry_age_seconds is not None
        assert "High" in status.priority_counts
        assert issue.id in status.issue_ids

    def test_mixed_priority_dequeue_order(self):
        """Comprehensive test with all priority levels."""
        q = PriorityQueue()
        issues = {
            "N-1": _make_issue("N-1", priority=LINEAR_PRIORITY_NO_PRIORITY),
            "L-1": _make_issue("L-1", priority=LINEAR_PRIORITY_LOW),
            "M-1": _make_issue("M-1", priority=LINEAR_PRIORITY_MEDIUM),
            "H-1": _make_issue("H-1", priority=LINEAR_PRIORITY_HIGH),
            "U-1": _make_issue("U-1", priority=LINEAR_PRIORITY_URGENT),
        }

        for issue in issues.values():
            q.enqueue(issue)

        expected_order = ["U-1", "H-1", "M-1", "L-1", "N-1"]
        for identifier in expected_order:
            dequeued = q.dequeue()
            assert dequeued is not None
            assert dequeued.identifier == identifier

    def test_issue_with_no_priority_value(self):
        """Issues with None priority should go to the end."""
        q = PriorityQueue()
        no_pri = _make_issue("NO-1", priority=None)
        urgent = _make_issue("U-1", priority=LINEAR_PRIORITY_URGENT)

        q.enqueue(no_pri)
        q.enqueue(urgent)

        assert q.dequeue() is urgent
        assert q.dequeue() is no_pri
