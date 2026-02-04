"""
Event Queue implementation with optional Rust acceleration.

Events are processed in chronological order based on their timestamp.
For events with the same timestamp, insertion order is preserved (stable sort).

The queue automatically uses a high-performance Rust implementation if available,
falling back to Python's heapq otherwise.
"""

import heapq
from datetime import datetime
from typing import Generator, List, Optional, Tuple

from src.core.events import Event

# Try to import Rust implementation
try:
    from native.rust._backtester import RustEventQueue
    HAS_RUST_QUEUE = True
except ImportError:
    HAS_RUST_QUEUE = False
    RustEventQueue = None  # type: ignore


class PythonEventQueue:
    """
    Pure Python priority queue for events ordered by timestamp.

    Uses a min-heap to efficiently maintain chronological ordering.
    Events with the same timestamp are processed in FIFO order
    (stable sort via counter).

    This is the fallback implementation when Rust is not available.
    """

    def __init__(self) -> None:
        """Initialize an empty event queue."""
        self._queue: List[Tuple[datetime, int, Event]] = []
        self._counter: int = 0
        self._processed_count: int = 0

    def put(self, event: Event) -> None:
        """Add an event to the queue. Time complexity: O(log n)"""
        heapq.heappush(
            self._queue,
            (event.timestamp, self._counter, event)
        )
        self._counter += 1

    def get(self) -> Optional[Event]:
        """Remove and return the earliest event. Time complexity: O(log n)"""
        if not self._queue:
            return None
        _, _, event = heapq.heappop(self._queue)
        self._processed_count += 1
        return event

    def peek(self) -> Optional[Event]:
        """Look at the earliest event without removing it. Time complexity: O(1)"""
        if not self._queue:
            return None
        return self._queue[0][2]

    def peek_time(self) -> Optional[datetime]:
        """Get the timestamp of the earliest event. Time complexity: O(1)"""
        if not self._queue:
            return None
        return self._queue[0][0]

    def put_batch(self, events: List[Event]) -> None:
        """Add multiple events efficiently using heapify."""
        for event in events:
            self._queue.append((event.timestamp, self._counter, event))
            self._counter += 1
        heapq.heapify(self._queue)

    def clear(self) -> None:
        """Remove all events from the queue."""
        self._queue.clear()
        self._counter = 0

    def __len__(self) -> int:
        return len(self._queue)

    def __bool__(self) -> bool:
        return bool(self._queue)

    @property
    def is_empty(self) -> bool:
        return len(self._queue) == 0

    @property
    def size(self) -> int:
        return len(self._queue)

    @property
    def total_events_added(self) -> int:
        return self._counter

    @property
    def processed_count(self) -> int:
        return self._processed_count


class EventQueue:
    """
    Priority queue for events ordered by timestamp.

    Uses a high-performance Rust implementation if available,
    falling back to Python's heapq otherwise.

    Example:
        >>> queue = EventQueue()
        >>> queue.put(BarEvent(timestamp=datetime.now(), ...))
        >>> queue.put(SignalEvent(timestamp=datetime.now(), ...))
        >>> event = queue.get()  # Returns earliest event
        >>> print(queue.backend)  # 'rust' or 'python'
    """

    def __init__(self, use_native: bool = True) -> None:
        """
        Initialize an empty event queue.

        Args:
            use_native: Whether to use Rust implementation if available.
                       Set to False to force Python implementation.
        """
        self._use_native = use_native and HAS_RUST_QUEUE

        if self._use_native:
            self._rust_queue = RustEventQueue()
            self._python_queue: Optional[PythonEventQueue] = None
        else:
            self._rust_queue = None
            self._python_queue = PythonEventQueue()

    @property
    def backend(self) -> str:
        """Return the backend being used ('rust' or 'python')."""
        return "rust" if self._use_native else "python"

    def put(self, event: Event) -> None:
        """
        Add an event to the queue.

        Time complexity: O(log n)

        Args:
            event: The event to add
        """
        if self._use_native:
            self._rust_queue.put(event)
        else:
            self._python_queue.put(event)

    def get(self) -> Optional[Event]:
        """
        Remove and return the earliest event.

        Time complexity: O(log n)

        Returns:
            The earliest event, or None if queue is empty
        """
        if self._use_native:
            return self._rust_queue.get()
        else:
            return self._python_queue.get()

    def peek(self) -> Optional[Event]:
        """
        Look at the earliest event without removing it.

        Time complexity: O(1)

        Returns:
            The earliest event, or None if queue is empty
        """
        if self._use_native:
            return self._rust_queue.peek()
        else:
            return self._python_queue.peek()

    def peek_time(self) -> Optional[datetime]:
        """
        Get the timestamp of the earliest event.

        Time complexity: O(1)

        Returns:
            Timestamp of earliest event, or None if queue is empty
        """
        if self._use_native:
            # Rust returns nanoseconds, convert to datetime
            ns = self._rust_queue.peek_time_ns()
            if ns is None:
                return None
            return datetime.fromtimestamp(ns / 1_000_000_000)
        else:
            return self._python_queue.peek_time()

    def put_batch(self, events: List[Event]) -> None:
        """
        Add multiple events to the queue efficiently.

        For large batches, this uses heapify which is O(n) instead
        of O(n log n) for individual insertions.

        Args:
            events: List of events to add
        """
        if self._use_native:
            self._rust_queue.put_batch(events)
        else:
            self._python_queue.put_batch(events)

    def clear(self) -> None:
        """Remove all events from the queue."""
        if self._use_native:
            self._rust_queue.clear()
        else:
            self._python_queue.clear()

    def __len__(self) -> int:
        """Return the number of events in the queue."""
        if self._use_native:
            return self._rust_queue.size
        else:
            return len(self._python_queue)

    def __bool__(self) -> bool:
        """Return True if queue is not empty."""
        if self._use_native:
            return not self._rust_queue.is_empty
        else:
            return bool(self._python_queue)

    @property
    def is_empty(self) -> bool:
        """Check if the queue is empty."""
        if self._use_native:
            return self._rust_queue.is_empty
        else:
            return self._python_queue.is_empty

    @property
    def size(self) -> int:
        """Return the number of events in the queue."""
        if self._use_native:
            return self._rust_queue.size
        else:
            return self._python_queue.size

    @property
    def total_events_added(self) -> int:
        """Return total number of events ever added to the queue."""
        if self._use_native:
            return self._rust_queue.total_events_added
        else:
            return self._python_queue.total_events_added

    @property
    def processed_count(self) -> int:
        """Return number of events that have been processed (removed)."""
        if self._use_native:
            return self._rust_queue.processed_count
        else:
            return self._python_queue.processed_count

    def iter_events(self) -> Generator[Event, None, None]:
        """
        Iterate over all events in chronological order.

        This removes events from the queue as they are yielded.

        Yields:
            Events in chronological order
        """
        while not self.is_empty:
            event = self.get()
            if event is not None:
                yield event

    def get_events_until(self, until: datetime) -> List[Event]:
        """
        Get all events up to and including a given timestamp.

        Args:
            until: Maximum timestamp (inclusive)

        Returns:
            List of events with timestamp <= until
        """
        events = []
        while not self.is_empty:
            peek_time = self.peek_time()
            if peek_time is None or peek_time > until:
                break
            event = self.get()
            if event is not None:
                events.append(event)
        return events

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"EventQueue(backend='{self.backend}', size={self.size}, "
            f"total_added={self.total_events_added}, "
            f"processed={self.processed_count})"
        )


class MultiEventQueue:
    """
    Manages multiple event queues for different event types.

    Useful for separating market events from order events
    while maintaining overall chronological ordering.
    """

    def __init__(self, use_native: bool = True) -> None:
        """
        Initialize multi-queue.

        Args:
            use_native: Whether to use Rust implementation for queues
        """
        self._use_native = use_native
        self._queues: dict[str, EventQueue] = {}
        self._main_queue = EventQueue(use_native=use_native)

    def get_queue(self, name: str) -> EventQueue:
        """
        Get or create a named queue.

        Args:
            name: Queue identifier

        Returns:
            The event queue for this name
        """
        if name not in self._queues:
            self._queues[name] = EventQueue(use_native=self._use_native)
        return self._queues[name]

    def put(self, event: Event, queue_name: Optional[str] = None) -> None:
        """
        Add event to a specific queue or the main queue.

        Args:
            event: Event to add
            queue_name: Optional queue name (uses main queue if None)
        """
        if queue_name:
            self.get_queue(queue_name).put(event)
        else:
            self._main_queue.put(event)

    def get_next_event(self) -> Optional[Tuple[str, Event]]:
        """
        Get the next chronological event across all queues.

        Returns:
            Tuple of (queue_name, event) or None if all queues empty
        """
        earliest_time: Optional[datetime] = None
        earliest_queue: Optional[str] = None

        # Check main queue
        main_time = self._main_queue.peek_time()
        if main_time is not None:
            earliest_time = main_time
            earliest_queue = 'main'

        # Check named queues
        for name, queue in self._queues.items():
            queue_time = queue.peek_time()
            if queue_time is not None:
                if earliest_time is None or queue_time < earliest_time:
                    earliest_time = queue_time
                    earliest_queue = name

        if earliest_queue is None:
            return None

        if earliest_queue == 'main':
            event = self._main_queue.get()
        else:
            event = self._queues[earliest_queue].get()

        return (earliest_queue, event) if event else None

    @property
    def total_size(self) -> int:
        """Return total events across all queues."""
        total = len(self._main_queue)
        for queue in self._queues.values():
            total += len(queue)
        return total

    @property
    def backend(self) -> str:
        """Return the backend being used for queues."""
        return self._main_queue.backend
