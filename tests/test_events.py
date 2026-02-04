"""Tests for event types and event queue."""

import pytest
from datetime import datetime
from decimal import Decimal
from uuid import uuid4

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.events import (
    Event,
    BarEvent,
    SignalEvent,
    OrderEvent,
    FillEvent,
)
from src.core.event_queue import EventQueue


class TestBarEvent:
    """Tests for BarEvent."""

    def test_create_bar_event(self):
        """Test creating a bar event."""
        bar = BarEvent(
            timestamp=datetime(2023, 1, 1, 9, 30),
            event_id=uuid4(),
            symbol='AAPL',
            open=Decimal('150.00'),
            high=Decimal('152.00'),
            low=Decimal('149.00'),
            close=Decimal('151.50'),
            volume=1000000,
            bar_type='1D',
        )

        assert bar.symbol == 'AAPL'
        assert bar.open == Decimal('150.00')
        assert bar.high == Decimal('152.00')
        assert bar.low == Decimal('149.00')
        assert bar.close == Decimal('151.50')
        assert bar.volume == 1000000
        assert bar.data_type == 'BAR'

    def test_bar_event_immutable(self):
        """Test that bar events are immutable."""
        bar = BarEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='AAPL',
            open=Decimal('150.00'),
            high=Decimal('152.00'),
            low=Decimal('149.00'),
            close=Decimal('151.50'),
            volume=1000000,
        )

        with pytest.raises(AttributeError):
            bar.close = Decimal('160.00')


class TestSignalEvent:
    """Tests for SignalEvent."""

    def test_create_signal_event(self):
        """Test creating a signal event."""
        signal = SignalEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='AAPL',
            signal_type='LONG',
            strength=0.8,
            metadata={'reason': 'momentum'},
        )

        assert signal.symbol == 'AAPL'
        assert signal.signal_type == 'LONG'
        assert signal.strength == 0.8
        assert signal.metadata['reason'] == 'momentum'

    def test_signal_strength_validation(self):
        """Test that signal strength must be between 0 and 1."""
        with pytest.raises(ValueError):
            SignalEvent(
                timestamp=datetime(2023, 1, 1),
                symbol='AAPL',
                signal_type='LONG',
                strength=1.5,  # Invalid
            )


class TestOrderEvent:
    """Tests for OrderEvent."""

    def test_create_market_order(self):
        """Test creating a market order."""
        order = OrderEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            order_type='MARKET',
            side='BUY',
            quantity=100,
        )

        assert order.symbol == 'AAPL'
        assert order.order_type == 'MARKET'
        assert order.side == 'BUY'
        assert order.quantity == 100
        assert order.is_buy is True
        assert order.is_sell is False

    def test_create_limit_order(self):
        """Test creating a limit order."""
        order = OrderEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            order_type='LIMIT',
            side='SELL',
            quantity=50,
            limit_price=Decimal('155.00'),
        )

        assert order.order_type == 'LIMIT'
        assert order.limit_price == Decimal('155.00')

    def test_limit_order_requires_limit_price(self):
        """Test that limit orders require a limit price."""
        with pytest.raises(ValueError):
            OrderEvent(
                timestamp=datetime(2023, 1, 1),
                order_id=uuid4(),
                symbol='AAPL',
                order_type='LIMIT',
                side='BUY',
                quantity=100,
                # Missing limit_price
            )

    def test_stop_order_requires_stop_price(self):
        """Test that stop orders require a stop price."""
        with pytest.raises(ValueError):
            OrderEvent(
                timestamp=datetime(2023, 1, 1),
                order_id=uuid4(),
                symbol='AAPL',
                order_type='STOP',
                side='SELL',
                quantity=100,
                # Missing stop_price
            )

    def test_quantity_must_be_positive(self):
        """Test that order quantity must be positive."""
        with pytest.raises(ValueError):
            OrderEvent(
                timestamp=datetime(2023, 1, 1),
                order_id=uuid4(),
                symbol='AAPL',
                order_type='MARKET',
                side='BUY',
                quantity=0,
            )


class TestEventQueue:
    """Tests for EventQueue."""

    def test_empty_queue(self):
        """Test empty queue behavior."""
        queue = EventQueue()

        assert queue.is_empty is True
        assert len(queue) == 0
        assert queue.get() is None
        assert queue.peek() is None

    def test_put_and_get(self):
        """Test basic put and get operations."""
        queue = EventQueue()

        event = BarEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='AAPL',
            open=Decimal('150'),
            high=Decimal('151'),
            low=Decimal('149'),
            close=Decimal('150.50'),
            volume=1000,
        )

        queue.put(event)

        assert queue.is_empty is False
        assert len(queue) == 1

        retrieved = queue.get()
        assert retrieved == event
        assert queue.is_empty is True

    def test_chronological_ordering(self):
        """Test that events are returned in chronological order."""
        queue = EventQueue()

        # Add events out of order
        event1 = BarEvent(
            timestamp=datetime(2023, 1, 1, 10, 0),
            symbol='AAPL',
            open=Decimal('150'),
            high=Decimal('151'),
            low=Decimal('149'),
            close=Decimal('150'),
            volume=1000,
        )

        event2 = BarEvent(
            timestamp=datetime(2023, 1, 1, 9, 0),
            symbol='AAPL',
            open=Decimal('149'),
            high=Decimal('150'),
            low=Decimal('148'),
            close=Decimal('149'),
            volume=1000,
        )

        event3 = BarEvent(
            timestamp=datetime(2023, 1, 1, 11, 0),
            symbol='AAPL',
            open=Decimal('151'),
            high=Decimal('152'),
            low=Decimal('150'),
            close=Decimal('151'),
            volume=1000,
        )

        queue.put(event1)
        queue.put(event2)
        queue.put(event3)

        # Should come out in chronological order
        assert queue.get().timestamp == datetime(2023, 1, 1, 9, 0)
        assert queue.get().timestamp == datetime(2023, 1, 1, 10, 0)
        assert queue.get().timestamp == datetime(2023, 1, 1, 11, 0)

    def test_peek(self):
        """Test peek without removing."""
        queue = EventQueue()

        event = BarEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='AAPL',
            open=Decimal('150'),
            high=Decimal('151'),
            low=Decimal('149'),
            close=Decimal('150'),
            volume=1000,
        )

        queue.put(event)

        # Peek should not remove
        peeked = queue.peek()
        assert peeked == event
        assert len(queue) == 1

        # Can peek multiple times
        peeked2 = queue.peek()
        assert peeked2 == event

    def test_batch_put(self):
        """Test adding multiple events at once."""
        queue = EventQueue()

        events = [
            BarEvent(
                timestamp=datetime(2023, 1, 1, 9, i),
                symbol='AAPL',
                open=Decimal('150'),
                high=Decimal('151'),
                low=Decimal('149'),
                close=Decimal('150'),
                volume=1000,
            )
            for i in range(10)
        ]

        queue.put_batch(events)

        assert len(queue) == 10

    def test_iter_events(self):
        """Test iterating through events."""
        queue = EventQueue()

        for i in range(5):
            event = BarEvent(
                timestamp=datetime(2023, 1, 1, 9, i),
                symbol='AAPL',
                open=Decimal('150'),
                high=Decimal('151'),
                low=Decimal('149'),
                close=Decimal('150'),
                volume=1000,
            )
            queue.put(event)

        events = list(queue.iter_events())
        assert len(events) == 5
        assert queue.is_empty is True
