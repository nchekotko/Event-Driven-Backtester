"""
Execution Handler for order management and fill simulation.

Responsible for:
- Managing order lifecycle (submission, fill, cancel)
- Simulating realistic execution with slippage and commission
- Handling different order types (market, limit, stop)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from src.core.events import (
    BarEvent,
    FillEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
)
from src.core.event_queue import EventQueue
from src.execution.commission import CommissionModel, ZeroCommission
from src.execution.slippage import SlippageModel, ZeroSlippage


@dataclass
class PendingOrder:
    """Tracks state of a pending order."""
    order: OrderEvent
    submitted_time: datetime
    status: str = 'PENDING'  # PENDING, PARTIAL, FILLED, CANCELLED
    filled_quantity: int = 0
    remaining_quantity: int = 0
    avg_fill_price: Decimal = Decimal('0')

    def __post_init__(self) -> None:
        self.remaining_quantity = self.order.quantity


class ExecutionHandler(ABC):
    """
    Abstract base class for execution handlers.

    Execution handlers convert signals to orders and simulate
    or route orders for execution.
    """

    def __init__(
        self,
        events: Optional[EventQueue] = None,
        commission_model: Optional[CommissionModel] = None,
        slippage_model: Optional[SlippageModel] = None,
    ) -> None:
        """
        Initialize execution handler.

        Args:
            events: Event queue for publishing fills
            commission_model: Model for calculating commissions
            slippage_model: Model for calculating slippage
        """
        self.events = events
        self.commission_model = commission_model or ZeroCommission()
        self.slippage_model = slippage_model or ZeroSlippage()

        # Track pending orders
        self.pending_orders: Dict[UUID, PendingOrder] = {}

        # Statistics
        self._orders_submitted: int = 0
        self._orders_filled: int = 0
        self._orders_cancelled: int = 0

    @abstractmethod
    def execute_order(self, order: OrderEvent) -> None:
        """
        Submit an order for execution.

        Args:
            order: The order to execute
        """
        pass

    @abstractmethod
    def process_market_event(self, event: MarketEvent) -> None:
        """
        Process market event to check for order fills.

        Args:
            event: Market event that may trigger fills
        """
        pass

    def cancel_order(self, order_id: UUID) -> bool:
        """
        Cancel a pending order.

        Args:
            order_id: ID of order to cancel

        Returns:
            True if order was cancelled, False if not found
        """
        if order_id in self.pending_orders:
            pending = self.pending_orders[order_id]
            pending.status = 'CANCELLED'
            del self.pending_orders[order_id]
            self._orders_cancelled += 1
            return True
        return False

    def get_pending_orders(self, symbol: Optional[str] = None) -> List[PendingOrder]:
        """
        Get all pending orders, optionally filtered by symbol.

        Args:
            symbol: Optional symbol filter

        Returns:
            List of pending orders
        """
        orders = list(self.pending_orders.values())
        if symbol:
            orders = [o for o in orders if o.order.symbol == symbol]
        return orders

    @property
    def stats(self) -> Dict[str, int]:
        """Return execution statistics."""
        return {
            'orders_submitted': self._orders_submitted,
            'orders_filled': self._orders_filled,
            'orders_cancelled': self._orders_cancelled,
            'orders_pending': len(self.pending_orders),
        }


class SimulatedExecutionHandler(ExecutionHandler):
    """
    Simulated execution handler for backtesting.

    Simulates realistic order execution with:
    - Market, limit, stop, and stop-limit order types
    - Slippage based on order size and market volume
    - Partial fills for large orders
    - Commission calculation
    """

    def __init__(
        self,
        fill_probability: float = 1.0,
        max_participation: float = 0.05,
        allow_partial_fills: bool = True,
        use_next_bar_open: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Initialize simulated execution handler.

        Args:
            fill_probability: Probability of order filling (0-1)
            max_participation: Max order size as % of bar volume
            allow_partial_fills: Whether to allow partial fills
            use_next_bar_open: Use next bar's open for market orders
            **kwargs: Arguments passed to ExecutionHandler
        """
        super().__init__(**kwargs)
        self.fill_probability = fill_probability
        self.max_participation = max_participation
        self.allow_partial_fills = allow_partial_fills
        self.use_next_bar_open = use_next_bar_open

        # Track unfilled market orders to fill on next bar
        self._pending_market_orders: List[PendingOrder] = []

    def execute_order(self, order: OrderEvent) -> None:
        """Submit order for simulated execution."""
        self._orders_submitted += 1

        pending = PendingOrder(
            order=order,
            submitted_time=order.timestamp,
        )

        if order.order_type == 'MARKET':
            if self.use_next_bar_open:
                # Queue for next bar fill
                self._pending_market_orders.append(pending)
            else:
                # Immediate fill at current price (not realistic but fast)
                self.pending_orders[order.order_id] = pending
        else:
            # Limit/Stop orders wait for price conditions
            self.pending_orders[order.order_id] = pending

    def process_market_event(self, event: MarketEvent) -> None:
        """Process market event and fill eligible orders."""
        if not isinstance(event, BarEvent):
            return

        # First, fill queued market orders at open
        self._fill_market_orders(event)

        # Then, check limit/stop orders
        self._check_limit_stop_orders(event)

    def _fill_market_orders(self, bar: BarEvent) -> None:
        """Fill pending market orders at bar open."""
        orders_to_remove = []

        for pending in self._pending_market_orders:
            if pending.order.symbol != bar.symbol:
                continue

            # Check fill probability
            import random
            if random.random() > self.fill_probability:
                continue

            # Fill at open price
            fill_price = bar.open

            # Calculate slippage
            slippage = self.slippage_model.calculate_slippage(
                pending.order,
                fill_price,
                bar.volume,
            )

            # Apply slippage
            if pending.order.side == 'BUY':
                fill_price = fill_price + slippage
            else:
                fill_price = fill_price - slippage

            # Calculate fill quantity
            fill_quantity = self._calculate_fill_quantity(
                pending.order.quantity,
                bar.volume,
            )

            # Create fill event
            self._create_fill(pending, fill_quantity, fill_price, bar)

            if pending.remaining_quantity <= 0:
                orders_to_remove.append(pending)

        # Remove filled orders
        for pending in orders_to_remove:
            self._pending_market_orders.remove(pending)

    def _check_limit_stop_orders(self, bar: BarEvent) -> None:
        """Check and fill limit/stop orders based on bar prices."""
        orders_to_remove = []

        for order_id, pending in self.pending_orders.items():
            if pending.order.symbol != bar.symbol:
                continue

            order = pending.order
            fill_price = None

            # Check fill conditions based on order type
            if order.order_type == 'LIMIT':
                fill_price = self._check_limit_order(order, bar)

            elif order.order_type == 'STOP':
                fill_price = self._check_stop_order(order, bar)

            elif order.order_type == 'STOP_LIMIT':
                fill_price = self._check_stop_limit_order(order, bar)

            if fill_price is not None:
                # Calculate slippage
                slippage = self.slippage_model.calculate_slippage(
                    order,
                    fill_price,
                    bar.volume,
                )

                # Apply slippage
                if order.side == 'BUY':
                    fill_price = fill_price + slippage
                else:
                    fill_price = fill_price - slippage

                # Calculate fill quantity
                fill_quantity = self._calculate_fill_quantity(
                    pending.remaining_quantity,
                    bar.volume,
                )

                # Create fill
                self._create_fill(pending, fill_quantity, fill_price, bar)

                if pending.remaining_quantity <= 0:
                    orders_to_remove.append(order_id)

        # Remove filled orders
        for order_id in orders_to_remove:
            del self.pending_orders[order_id]

    def _check_limit_order(
        self,
        order: OrderEvent,
        bar: BarEvent
    ) -> Optional[Decimal]:
        """
        Check if limit order can fill.

        Returns fill price or None if not fillable.
        """
        if order.side == 'BUY':
            # Buy limit fills if bar low <= limit price
            if bar.low <= order.limit_price:
                # Fill at limit price or open if lower
                return min(order.limit_price, bar.open)
        else:
            # Sell limit fills if bar high >= limit price
            if bar.high >= order.limit_price:
                # Fill at limit price or open if higher
                return max(order.limit_price, bar.open)

        return None

    def _check_stop_order(
        self,
        order: OrderEvent,
        bar: BarEvent
    ) -> Optional[Decimal]:
        """
        Check if stop order can fill.

        Returns fill price or None if not triggered.
        """
        if order.side == 'BUY':
            # Buy stop triggers if bar high >= stop price
            if bar.high >= order.stop_price:
                # Fill at stop price or worse
                return max(order.stop_price, bar.open)
        else:
            # Sell stop triggers if bar low <= stop price
            if bar.low <= order.stop_price:
                # Fill at stop price or worse
                return min(order.stop_price, bar.open)

        return None

    def _check_stop_limit_order(
        self,
        order: OrderEvent,
        bar: BarEvent
    ) -> Optional[Decimal]:
        """
        Check if stop-limit order can fill.

        First checks if stop is triggered, then checks limit.
        """
        # Check if stop triggered
        stop_triggered = False

        if order.side == 'BUY':
            if bar.high >= order.stop_price:
                stop_triggered = True
        else:
            if bar.low <= order.stop_price:
                stop_triggered = True

        if not stop_triggered:
            return None

        # Stop triggered - now check limit
        return self._check_limit_order(order, bar)

    def _calculate_fill_quantity(
        self,
        order_quantity: int,
        bar_volume: int
    ) -> int:
        """
        Calculate how many shares can fill in this bar.

        Limits participation to max_participation of bar volume.
        """
        if not self.allow_partial_fills:
            return order_quantity

        if bar_volume == 0:
            return order_quantity  # No volume data, fill all

        max_fillable = int(bar_volume * self.max_participation)

        if max_fillable == 0:
            max_fillable = order_quantity  # Very small volume, fill all

        return min(order_quantity, max_fillable)

    def _create_fill(
        self,
        pending: PendingOrder,
        fill_quantity: int,
        fill_price: Decimal,
        bar: BarEvent
    ) -> None:
        """Create and publish a fill event."""
        order = pending.order

        # Calculate commission
        commission = self.commission_model.calculate_commission(
            fill_quantity,
            fill_price,
        )

        # Calculate slippage (already included in fill_price)
        slippage = Decimal('0')

        # Create fill event
        is_partial = fill_quantity < pending.remaining_quantity

        fill = FillEvent(
            timestamp=bar.timestamp,
            event_id=uuid4(),
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_quantity,
            fill_price=fill_price,
            commission=commission,
            slippage=slippage,
            exchange='SIMULATED',
            is_partial=is_partial,
        )

        # Update pending order state
        pending.filled_quantity += fill_quantity
        pending.remaining_quantity -= fill_quantity

        # Update average fill price
        old_value = pending.avg_fill_price * Decimal(pending.filled_quantity - fill_quantity)
        new_value = fill_price * Decimal(fill_quantity)
        pending.avg_fill_price = (old_value + new_value) / Decimal(pending.filled_quantity)

        if pending.remaining_quantity <= 0:
            pending.status = 'FILLED'
            self._orders_filled += 1
        else:
            pending.status = 'PARTIAL'

        # Publish fill event
        if self.events:
            self.events.put(fill)

    def __repr__(self) -> str:
        return (
            f"SimulatedExecutionHandler("
            f"commission={self.commission_model}, "
            f"slippage={self.slippage_model})"
        )
