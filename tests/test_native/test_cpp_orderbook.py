"""
Tests for C++ order book implementation.

Verifies order book functionality and execution handler integration.
"""

import pytest
from decimal import Decimal
from datetime import datetime
from uuid import uuid4

from src.core.events import BarEvent, OrderEvent, QuoteEvent
from src.core.event_queue import EventQueue
from src.execution.orderbook_handler import (
    OrderBookExecutionHandler,
    PythonOrderBook,
    HAS_CPP_ORDERBOOK,
)

# Check if C++ is available
try:
    from native.cpp._cpp_orderbook import OrderBook as CppOrderBook
    HAS_CPP = True
except ImportError:
    HAS_CPP = False


class TestPythonOrderBook:
    """Test Python fallback order book."""

    def test_basic_book_operations(self):
        """Test setting bid/ask levels."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        book.set_bid(150.00, 100)
        book.set_ask(150.05, 100)

        assert book.best_bid == 150.00
        assert book.best_ask == 150.05
        assert book.spread == 0.05
        assert book.mid_price == 150.025

    def test_market_order_buy(self):
        """Test market buy order execution."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        # Set up book with multiple levels
        book.set_ask(150.05, 50)
        book.set_ask(150.10, 100)
        book.set_ask(150.15, 200)

        # Execute market buy for 100 shares
        fills = book.submit_market_order(1, True, 100)

        assert len(fills) >= 1
        total_filled = sum(f.fill_quantity for f in fills)
        assert total_filled == 100

    def test_market_order_sell(self):
        """Test market sell order execution."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        book.set_bid(149.95, 50)
        book.set_bid(149.90, 100)

        fills = book.submit_market_order(1, False, 100)

        total_filled = sum(f.fill_quantity for f in fills)
        assert total_filled == 100

    def test_limit_order_immediate_fill(self):
        """Test limit order that fills immediately."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        book.set_ask(150.00, 100)

        # Limit buy at 150.05 should fill at 150.00
        fills = book.submit_limit_order(1, True, 50, 150.05)

        assert len(fills) == 1
        assert fills[0].fill_price == 150.00
        assert fills[0].fill_quantity == 50

    def test_limit_order_no_fill(self):
        """Test limit order that doesn't fill."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        book.set_ask(150.10, 100)

        # Limit buy at 150.00 shouldn't fill
        fills = book.submit_limit_order(1, True, 50, 150.00)

        assert len(fills) == 0

    def test_market_impact_estimation(self):
        """Test market impact calculation."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        book.set_ask(150.00, 100)
        book.set_ask(150.10, 200)
        book.set_ask(150.20, 300)

        # Small order should have low impact
        small_impact = book.estimate_market_impact(True, 50)

        # Large order should have higher impact
        large_impact = book.estimate_market_impact(True, 500)

        assert large_impact > small_impact

    def test_depth_retrieval(self):
        """Test getting order book depth."""
        book = PythonOrderBook('AAPL', tick_size=0.01)

        book.set_bid(150.00, 100)
        book.set_bid(149.95, 200)
        book.set_bid(149.90, 300)

        depth = book.get_bid_depth(3)

        assert len(depth) == 3
        assert depth[0][0] == 150.00
        assert depth[1][0] == 149.95
        assert depth[2][0] == 149.90


@pytest.mark.skipif(not HAS_CPP, reason="C++ extension not available")
class TestCppOrderBook:
    """Test C++ order book implementation."""

    def test_cpp_book_operations(self):
        """Test basic C++ order book operations."""
        book = CppOrderBook('AAPL', 0.01)

        book.set_bid(150.00, 100)
        book.set_ask(150.05, 100)

        assert book.best_bid == 150.00
        assert book.best_ask == 150.05

    def test_cpp_market_order(self):
        """Test market order with C++ book."""
        book = CppOrderBook('AAPL', 0.01)

        book.set_ask(150.00, 100)

        fills = book.submit_market_order(1, True, 50)

        assert len(fills) == 1
        assert fills[0].fill_price == 150.00
        assert fills[0].fill_quantity == 50


class TestOrderBookExecutionHandler:
    """Test the execution handler wrapper."""

    def test_handler_creation(self):
        """Test creating execution handler."""
        handler = OrderBookExecutionHandler(
            symbols=['AAPL', 'GOOGL'],
            use_native=False,
        )

        assert handler.backend == 'python'

    def test_handler_market_data_update(self):
        """Test updating order book from market data."""
        handler = OrderBookExecutionHandler(
            symbols=['AAPL'],
            use_native=False,
        )

        # Create quote event
        quote = QuoteEvent(
            timestamp=datetime.now(),
            event_id=uuid4(),
            symbol='AAPL',
            bid_price=Decimal('150.00'),
            ask_price=Decimal('150.05'),
            bid_size=100,
            ask_size=100,
        )

        handler.process_market_event(quote)

        book_state = handler.get_book_state('AAPL')
        assert book_state is not None
        assert book_state['best_bid'] == 150.00
        assert book_state['best_ask'] == 150.05

    def test_handler_bar_update(self):
        """Test updating order book from bar data."""
        handler = OrderBookExecutionHandler(
            symbols=['AAPL'],
            use_native=False,
        )

        bar = BarEvent(
            timestamp=datetime.now(),
            event_id=uuid4(),
            symbol='AAPL',
            open=Decimal('150.00'),
            high=Decimal('151.00'),
            low=Decimal('149.00'),
            close=Decimal('150.50'),
            volume=10000,
        )

        handler.process_market_event(bar)

        book_state = handler.get_book_state('AAPL')
        assert book_state is not None
        assert book_state['best_bid'] is not None
        assert book_state['best_ask'] is not None

    def test_handler_order_execution(self):
        """Test executing order through handler."""
        events = EventQueue(use_native=False)
        handler = OrderBookExecutionHandler(
            symbols=['AAPL'],
            events=events,
            use_native=False,
        )

        # Set up book
        quote = QuoteEvent(
            timestamp=datetime.now(),
            event_id=uuid4(),
            symbol='AAPL',
            bid_price=Decimal('150.00'),
            ask_price=Decimal('150.05'),
            bid_size=1000,
            ask_size=1000,
        )
        handler.process_market_event(quote)

        # Execute order
        order = OrderEvent(
            timestamp=datetime.now(),
            event_id=uuid4(),
            order_id=uuid4(),
            symbol='AAPL',
            order_type='MARKET',
            side='BUY',
            quantity=100,
        )
        handler.execute_order(order)

        # Check fill event was generated
        fill = events.get()
        assert fill is not None
        assert fill.symbol == 'AAPL'
        assert fill.quantity <= 100

    def test_market_impact_estimation(self):
        """Test market impact estimation through handler."""
        handler = OrderBookExecutionHandler(
            symbols=['AAPL'],
            use_native=False,
        )

        # Set up book
        quote = QuoteEvent(
            timestamp=datetime.now(),
            event_id=uuid4(),
            symbol='AAPL',
            bid_price=Decimal('150.00'),
            ask_price=Decimal('150.05'),
            bid_size=1000,
            ask_size=1000,
        )
        handler.process_market_event(quote)

        impact = handler.get_market_impact('AAPL', 'BUY', 100)
        assert impact >= 0
