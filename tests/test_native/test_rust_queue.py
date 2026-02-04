"""
Tests for Rust event queue implementation.

These tests verify that the Rust implementation behaves identically
to the Python implementation.
"""

import pytest
from datetime import datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from src.core.events import BarEvent
from src.core.event_queue import EventQueue, PythonEventQueue

# Check if Rust is available
try:
    from native.rust._backtester import RustEventQueue
    HAS_RUST = True
except ImportError:
    HAS_RUST = False


def create_test_event(minutes_offset: int = 0) -> BarEvent:
    """Create a test BarEvent."""
    base_time = datetime(2023, 1, 1, 9, 30)
    return BarEvent(
        timestamp=base_time + timedelta(minutes=minutes_offset),
        event_id=uuid4(),
        symbol='AAPL',
        open=Decimal('150.00'),
        high=Decimal('151.00'),
        low=Decimal('149.00'),
        close=Decimal('150.50'),
        volume=10000,
    )


class TestEventQueueInterface:
    """Test that EventQueue interface works correctly."""

    def test_queue_put_get(self):
        """Test basic put and get operations."""
        queue = EventQueue(use_native=False)

        event1 = create_test_event(0)
        event2 = create_test_event(1)

        queue.put(event1)
        queue.put(event2)

        assert queue.size == 2
        assert not queue.is_empty

        result1 = queue.get()
        assert result1.timestamp == event1.timestamp

        result2 = queue.get()
        assert result2.timestamp == event2.timestamp

        assert queue.is_empty

    def test_queue_ordering(self):
        """Test that events are returned in chronological order."""
        queue = EventQueue(use_native=False)

        # Add events out of order
        event3 = create_test_event(3)
        event1 = create_test_event(1)
        event2 = create_test_event(2)

        queue.put(event3)
        queue.put(event1)
        queue.put(event2)

        result1 = queue.get()
        result2 = queue.get()
        result3 = queue.get()

        assert result1.timestamp < result2.timestamp < result3.timestamp

    def test_queue_peek(self):
        """Test peek operation."""
        queue = EventQueue(use_native=False)

        event = create_test_event(0)
        queue.put(event)

        peeked = queue.peek()
        assert peeked.timestamp == event.timestamp
        assert queue.size == 1  # Still in queue

    def test_queue_batch(self):
        """Test batch put operation."""
        queue = EventQueue(use_native=False)

        events = [create_test_event(i) for i in range(10)]
        queue.put_batch(events)

        assert queue.size == 10

    def test_queue_clear(self):
        """Test clear operation."""
        queue = EventQueue(use_native=False)

        for i in range(5):
            queue.put(create_test_event(i))

        queue.clear()
        assert queue.is_empty
        assert queue.size == 0


@pytest.mark.skipif(not HAS_RUST, reason="Rust extension not available")
class TestRustEventQueue:
    """Test Rust-specific event queue functionality."""

    def test_rust_backend_detection(self):
        """Test that Rust backend is correctly detected."""
        queue = EventQueue(use_native=True)
        assert queue.backend == "rust"

    def test_rust_queue_put_get(self):
        """Test basic put/get with Rust backend."""
        queue = EventQueue(use_native=True)

        event = create_test_event(0)
        queue.put(event)

        result = queue.get()
        assert result.timestamp == event.timestamp
        assert result.symbol == event.symbol

    def test_rust_queue_ordering(self):
        """Test chronological ordering with Rust backend."""
        queue = EventQueue(use_native=True)

        events = [create_test_event(i) for i in [5, 2, 8, 1, 9, 3]]
        for event in events:
            queue.put(event)

        prev_time = None
        while not queue.is_empty:
            event = queue.get()
            if prev_time is not None:
                assert event.timestamp >= prev_time
            prev_time = event.timestamp

    def test_rust_python_equivalence(self):
        """Test that Rust and Python implementations give same results."""
        python_queue = EventQueue(use_native=False)
        rust_queue = EventQueue(use_native=True)

        # Create events with known timestamps
        events = [create_test_event(i) for i in [3, 1, 4, 1, 5, 9, 2, 6]]

        for event in events:
            python_queue.put(event)
            rust_queue.put(event)

        # Both should return events in same order
        while not python_queue.is_empty:
            py_event = python_queue.get()
            rs_event = rust_queue.get()

            assert py_event.timestamp == rs_event.timestamp
            assert py_event.symbol == rs_event.symbol

        assert rust_queue.is_empty


class TestFallbackBehavior:
    """Test fallback behavior when Rust is not available."""

    def test_force_python_backend(self):
        """Test forcing Python backend."""
        queue = EventQueue(use_native=False)
        assert queue.backend == "python"

    def test_fallback_works(self):
        """Test that fallback to Python works correctly."""
        queue = EventQueue(use_native=False)

        for i in range(100):
            queue.put(create_test_event(i))

        assert queue.size == 100

        # Verify ordering
        prev_time = None
        while not queue.is_empty:
            event = queue.get()
            if prev_time is not None:
                assert event.timestamp >= prev_time
            prev_time = event.timestamp
