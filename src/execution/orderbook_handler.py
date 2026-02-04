"""
Order Book Execution Handler using C++ order book simulation.

Provides realistic tick-level execution with:
- Full limit order book simulation
- Market impact estimation
- FIFO order matching
- Support for market and limit orders

This handler uses a C++ order book implementation for performance,
with automatic fallback to a pure Python implementation.
"""

from abc import abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from src.core.events import (
    BarEvent,
    FillEvent,
    MarketEvent,
    OrderEvent,
    QuoteEvent,
)
from src.core.event_queue import EventQueue
from src.execution.handler import ExecutionHandler, PendingOrder
from src.execution.commission import CommissionModel, ZeroCommission
from src.execution.slippage import SlippageModel, ZeroSlippage

# Try to import C++ order book
try:
    from native.cpp._cpp_orderbook import OrderBook as CppOrderBook, Fill as CppFill
    HAS_CPP_ORDERBOOK = True
except ImportError:
    HAS_CPP_ORDERBOOK = False
    CppOrderBook = None
    CppFill = None


# ==================== Python Fallback Implementation ====================


@dataclass
class PythonFill:
    """Python equivalent of C++ Fill struct."""
    order_id: int
    fill_price: float
    fill_quantity: int
    commission: float = 0.0
    slippage: float = 0.0
    is_partial: bool = False


class PythonPriceLevel:
    """A single price level in the order book."""

    def __init__(self, price: float):
        self.price = price
        self.orders: List[Tuple[int, int]] = []  # (order_id, quantity)
        self.total_quantity = 0

    def add_order(self, order_id: int, quantity: int) -> None:
        self.orders.append((order_id, quantity))
        self.total_quantity += quantity

    def match(self, quantity: int, taker_order_id: int) -> Optional[PythonFill]:
        if not self.orders or quantity <= 0:
            return None

        order_id, available = self.orders[0]
        fill_qty = min(quantity, available)

        fill = PythonFill(
            order_id=taker_order_id,
            fill_price=self.price,
            fill_quantity=fill_qty,
            is_partial=(fill_qty < quantity)
        )

        self.orders[0] = (order_id, available - fill_qty)
        self.total_quantity -= fill_qty

        if self.orders[0][1] <= 0:
            self.orders.pop(0)

        return fill

    def is_empty(self) -> bool:
        return len(self.orders) == 0


class PythonOrderBook:
    """
    Pure Python order book fallback implementation.

    Provides the same interface as the C++ OrderBook but with
    simpler logic suitable for basic backtesting.
    """

    def __init__(self, symbol: str, tick_size: float = 0.01):
        self.symbol = symbol
        self.tick_size = tick_size
        self._bids: Dict[float, PythonPriceLevel] = {}  # price -> level
        self._asks: Dict[float, PythonPriceLevel] = {}

    def set_bid(self, price: float, quantity: int) -> None:
        """Set bid level from market data."""
        if quantity <= 0:
            self._bids.pop(price, None)
            return

        level = PythonPriceLevel(price)
        level.add_order(0, quantity)  # Synthetic order
        self._bids[price] = level

    def set_ask(self, price: float, quantity: int) -> None:
        """Set ask level from market data."""
        if quantity <= 0:
            self._asks.pop(price, None)
            return

        level = PythonPriceLevel(price)
        level.add_order(0, quantity)
        self._asks[price] = level

    def clear_level(self, price: float, is_bid: bool) -> None:
        """Clear a specific price level."""
        if is_bid:
            self._bids.pop(price, None)
        else:
            self._asks.pop(price, None)

    def submit_market_order(
        self,
        order_id: int,
        is_buy: bool,
        quantity: int
    ) -> List[PythonFill]:
        """Submit a market order and return fills."""
        return self._match_against_book(order_id, is_buy, quantity, None)

    def submit_limit_order(
        self,
        order_id: int,
        is_buy: bool,
        quantity: int,
        price: float
    ) -> List[PythonFill]:
        """Submit a limit order and return immediate fills."""
        fills = self._match_against_book(order_id, is_buy, quantity, price)

        # Add remaining to book
        filled = sum(f.fill_quantity for f in fills)
        remaining = quantity - filled

        if remaining > 0:
            self._add_to_book(order_id, is_buy, remaining, price)

        return fills

    def cancel_order(self, order_id: int) -> bool:
        """Cancel an order (not implemented in fallback)."""
        return False

    @property
    def best_bid(self) -> Optional[float]:
        """Get best bid price."""
        if not self._bids:
            return None
        return max(self._bids.keys())

    @property
    def best_ask(self) -> Optional[float]:
        """Get best ask price."""
        if not self._asks:
            return None
        return min(self._asks.keys())

    @property
    def mid_price(self) -> Optional[float]:
        """Get mid price."""
        bb = self.best_bid
        ba = self.best_ask
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2

    @property
    def spread(self) -> Optional[float]:
        """Get bid-ask spread."""
        bb = self.best_bid
        ba = self.best_ask
        if bb is None or ba is None:
            return None
        return ba - bb

    def get_bid_depth(self, levels: int = 5) -> List[Tuple[float, int]]:
        """Get bid depth at top N levels."""
        sorted_prices = sorted(self._bids.keys(), reverse=True)[:levels]
        return [(p, self._bids[p].total_quantity) for p in sorted_prices]

    def get_ask_depth(self, levels: int = 5) -> List[Tuple[float, int]]:
        """Get ask depth at top N levels."""
        sorted_prices = sorted(self._asks.keys())[:levels]
        return [(p, self._asks[p].total_quantity) for p in sorted_prices]

    def estimate_market_impact(self, is_buy: bool, quantity: int) -> float:
        """Estimate market impact as percentage."""
        if quantity <= 0:
            return 0.0

        levels = self._asks if is_buy else self._bids
        if not levels:
            return 0.0

        reference_price = min(levels.keys()) if is_buy else max(levels.keys())
        total_cost = 0.0
        remaining = quantity

        sorted_prices = sorted(levels.keys()) if is_buy else sorted(levels.keys(), reverse=True)

        for price in sorted_prices:
            if remaining <= 0:
                break

            available = levels[price].total_quantity
            fill_qty = min(remaining, available)
            total_cost += fill_qty * price
            remaining -= fill_qty

        if remaining > 0:
            # Not enough liquidity
            last_price = sorted_prices[-1] if sorted_prices else reference_price
            estimated_price = last_price * (1.01 if is_buy else 0.99)
            total_cost += remaining * estimated_price

        avg_price = total_cost / quantity
        return (avg_price - reference_price) / reference_price

    @property
    def bid_levels(self) -> int:
        return len(self._bids)

    @property
    def ask_levels(self) -> int:
        return len(self._asks)

    @property
    def total_bid_quantity(self) -> int:
        return sum(l.total_quantity for l in self._bids.values())

    @property
    def total_ask_quantity(self) -> int:
        return sum(l.total_quantity for l in self._asks.values())

    def _match_against_book(
        self,
        order_id: int,
        is_buy: bool,
        quantity: int,
        limit_price: Optional[float]
    ) -> List[PythonFill]:
        """Match order against opposite side of book."""
        fills = []
        opposite = self._asks if is_buy else self._bids
        remaining = quantity

        sorted_prices = sorted(opposite.keys()) if is_buy else sorted(opposite.keys(), reverse=True)
        levels_to_remove = []

        for price in sorted_prices:
            if remaining <= 0:
                break

            # Check limit price
            if limit_price is not None:
                if is_buy and price > limit_price:
                    break
                if not is_buy and price < limit_price:
                    break

            level = opposite[price]

            while remaining > 0 and not level.is_empty():
                fill = level.match(remaining, order_id)
                if fill:
                    remaining -= fill.fill_quantity
                    fills.append(fill)
                else:
                    break

            if level.is_empty():
                levels_to_remove.append(price)

        for price in levels_to_remove:
            del opposite[price]

        return fills

    def _add_to_book(
        self,
        order_id: int,
        is_buy: bool,
        quantity: int,
        price: float
    ) -> None:
        """Add order to book."""
        side = self._bids if is_buy else self._asks

        if price not in side:
            side[price] = PythonPriceLevel(price)

        side[price].add_order(order_id, quantity)


# ==================== Order Book Execution Handler ====================


class OrderBookExecutionHandler(ExecutionHandler):
    """
    Execution handler using full order book simulation.

    Uses C++ order book if available, falls back to Python.
    Provides more realistic execution than bar-level simulation
    with proper market impact modeling.

    Example:
        >>> handler = OrderBookExecutionHandler(
        ...     symbols=['AAPL', 'GOOGL'],
        ...     events=event_queue,
        ...     commission_model=PerShareCommission(0.01)
        ... )
        >>> handler.process_market_event(quote_event)  # Update book
        >>> handler.execute_order(order_event)  # Execute against book
    """

    def __init__(
        self,
        symbols: List[str],
        tick_size: float = 0.01,
        use_native: bool = True,
        events: Optional[EventQueue] = None,
        commission_model: Optional[CommissionModel] = None,
        slippage_model: Optional[SlippageModel] = None,
    ) -> None:
        """
        Initialize order book execution handler.

        Args:
            symbols: List of symbols to create order books for
            tick_size: Minimum price increment
            use_native: Whether to use C++ implementation if available
            events: Event queue for publishing fills
            commission_model: Model for calculating commissions
            slippage_model: Model for calculating additional slippage
        """
        super().__init__(
            events=events,
            commission_model=commission_model,
            slippage_model=slippage_model,
        )

        self.tick_size = tick_size
        self._use_native = use_native and HAS_CPP_ORDERBOOK

        # Initialize order books per symbol
        self._books: Dict[str, any] = {}
        OrderBookClass = CppOrderBook if self._use_native else PythonOrderBook

        for symbol in symbols:
            self._books[symbol] = OrderBookClass(symbol, tick_size)

        # Track order ID mapping (UUID -> int for C++)
        self._order_id_map: Dict[UUID, int] = {}
        self._next_order_id = 1

    @property
    def backend(self) -> str:
        """Return the backend being used ('cpp' or 'python')."""
        return "cpp" if self._use_native else "python"

    def execute_order(self, order: OrderEvent) -> None:
        """
        Submit an order for execution against the order book.

        Args:
            order: The order to execute
        """
        self._orders_submitted += 1

        if order.symbol not in self._books:
            # Create order book on demand
            OrderBookClass = CppOrderBook if self._use_native else PythonOrderBook
            self._books[order.symbol] = OrderBookClass(order.symbol, self.tick_size)

        book = self._books[order.symbol]

        # Map UUID to int for C++ compatibility
        int_order_id = self._next_order_id
        self._order_id_map[order.order_id] = int_order_id
        self._next_order_id += 1

        is_buy = order.side == 'BUY'

        # Execute based on order type
        if order.order_type == 'MARKET':
            fills = book.submit_market_order(
                int_order_id,
                is_buy,
                order.quantity
            )
        elif order.order_type == 'LIMIT':
            fills = book.submit_limit_order(
                int_order_id,
                is_buy,
                order.quantity,
                float(order.limit_price)
            )
        else:
            # Stop orders not supported by order book
            # Fall back to pending order tracking
            pending = PendingOrder(order=order, submitted_time=order.timestamp)
            self.pending_orders[order.order_id] = pending
            return

        # Convert fills to FillEvents
        for fill in fills:
            self._publish_fill(order, fill)

    def process_market_event(self, event: MarketEvent) -> None:
        """
        Process market event to update order book.

        Args:
            event: Market event that updates the book
        """
        if isinstance(event, QuoteEvent):
            self._update_from_quote(event)
        elif isinstance(event, BarEvent):
            self._update_from_bar(event)

    def _update_from_quote(self, quote: QuoteEvent) -> None:
        """Update book from quote event."""
        if quote.symbol not in self._books:
            OrderBookClass = CppOrderBook if self._use_native else PythonOrderBook
            self._books[quote.symbol] = OrderBookClass(quote.symbol, self.tick_size)

        book = self._books[quote.symbol]
        book.set_bid(float(quote.bid_price), quote.bid_size)
        book.set_ask(float(quote.ask_price), quote.ask_size)

    def _update_from_bar(self, bar: BarEvent) -> None:
        """
        Update book from bar event.

        Creates a synthetic order book based on bar data.
        """
        if bar.symbol not in self._books:
            OrderBookClass = CppOrderBook if self._use_native else PythonOrderBook
            self._books[bar.symbol] = OrderBookClass(bar.symbol, self.tick_size)

        book = self._books[bar.symbol]

        # Use close as mid, estimate spread based on volatility
        close = float(bar.close)
        high = float(bar.high)
        low = float(bar.low)

        # Estimate spread from bar range (simplified)
        range_pct = (high - low) / close if close > 0 else 0.001
        spread = max(close * range_pct * 0.1, self.tick_size)  # 10% of range

        bid_price = close - spread / 2
        ask_price = close + spread / 2

        # Estimate depth from volume
        volume_per_side = bar.volume // 2 if bar.volume > 0 else 1000

        book.set_bid(bid_price, volume_per_side)
        book.set_ask(ask_price, volume_per_side)

    def _publish_fill(self, order: OrderEvent, fill) -> None:
        """Convert C++/Python fill to FillEvent and publish."""
        # Calculate commission
        commission = self.commission_model.calculate_commission(
            fill.fill_quantity,
            Decimal(str(fill.fill_price)),
        )

        # Create fill event
        fill_event = FillEvent(
            timestamp=order.timestamp,
            event_id=uuid4(),
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill.fill_quantity,
            fill_price=Decimal(str(fill.fill_price)),
            commission=commission,
            slippage=Decimal('0'),  # Slippage already in fill price
            exchange='ORDERBOOK_SIM',
            is_partial=fill.is_partial,
        )

        if not fill.is_partial:
            self._orders_filled += 1

        # Publish to event queue
        if self.events:
            self.events.put(fill_event)

    def get_market_impact(self, symbol: str, side: str, quantity: int) -> float:
        """
        Estimate market impact before execution.

        Args:
            symbol: Trading symbol
            side: 'BUY' or 'SELL'
            quantity: Order quantity

        Returns:
            Estimated impact as percentage (e.g., 0.001 = 0.1%)
        """
        if symbol not in self._books:
            return 0.0

        book = self._books[symbol]
        is_buy = side == 'BUY'
        return book.estimate_market_impact(is_buy, quantity)

    def get_book_state(self, symbol: str) -> Optional[Dict]:
        """
        Get current order book state for a symbol.

        Returns:
            Dictionary with best_bid, best_ask, spread, bid_depth, ask_depth
            or None if symbol not found
        """
        if symbol not in self._books:
            return None

        book = self._books[symbol]
        return {
            'symbol': symbol,
            'best_bid': book.best_bid,
            'best_ask': book.best_ask,
            'mid_price': book.mid_price,
            'spread': book.spread,
            'bid_depth': book.get_bid_depth(5),
            'ask_depth': book.get_ask_depth(5),
            'bid_levels': book.bid_levels,
            'ask_levels': book.ask_levels,
        }

    def __repr__(self) -> str:
        return (
            f"OrderBookExecutionHandler(backend='{self.backend}', "
            f"symbols={list(self._books.keys())}, "
            f"commission={self.commission_model}, "
            f"slippage={self.slippage_model})"
        )
