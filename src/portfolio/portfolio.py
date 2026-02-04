"""
Portfolio State Management.

The Portfolio class maintains the current state of all positions,
cash, and calculates PnL and various portfolio metrics.
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from src.core.events import FillEvent
from src.data.base import DataHandler


@dataclass
class Position:
    """
    Represents a position in a single security.

    Tracks quantity, average entry price, realized and unrealized PnL,
    and total commissions paid.
    """
    symbol: str
    quantity: int = 0  # Positive for long, negative for short
    avg_entry_price: Decimal = Decimal('0')
    current_price: Decimal = Decimal('0')
    realized_pnl: Decimal = Decimal('0')
    unrealized_pnl: Decimal = Decimal('0')
    total_commission: Decimal = Decimal('0')

    # Trade tracking
    entry_time: Optional[datetime] = None
    num_trades: int = 0

    @property
    def market_value(self) -> Decimal:
        """Current market value of the position."""
        return Decimal(self.quantity) * self.current_price

    @property
    def cost_basis(self) -> Decimal:
        """Total cost basis of the position."""
        return Decimal(abs(self.quantity)) * self.avg_entry_price

    @property
    def total_pnl(self) -> Decimal:
        """Total PnL (realized + unrealized)."""
        return self.realized_pnl + self.unrealized_pnl

    @property
    def is_long(self) -> bool:
        """Check if position is long."""
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        """Check if position is short."""
        return self.quantity < 0

    @property
    def is_flat(self) -> bool:
        """Check if position is flat (no position)."""
        return self.quantity == 0

    @property
    def return_pct(self) -> float:
        """Return percentage on cost basis."""
        if self.cost_basis == 0:
            return 0.0
        return float(self.total_pnl / self.cost_basis) * 100

    def update_price(self, price: Decimal) -> None:
        """
        Update current price and recalculate unrealized PnL.

        Args:
            price: New market price
        """
        self.current_price = price

        if self.quantity > 0:  # Long position
            self.unrealized_pnl = Decimal(self.quantity) * (
                self.current_price - self.avg_entry_price
            )
        elif self.quantity < 0:  # Short position
            self.unrealized_pnl = Decimal(-self.quantity) * (
                self.avg_entry_price - self.current_price
            )
        else:
            self.unrealized_pnl = Decimal('0')


@dataclass
class EquityPoint:
    """A point in the equity curve time series."""
    timestamp: datetime
    total_value: Decimal
    cash: Decimal
    positions_value: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal


class Portfolio:
    """
    Manages portfolio state and calculates metrics.

    Responsibilities:
    - Track positions and cash
    - Update positions on fills
    - Calculate portfolio value and PnL
    - Maintain equity curve for analysis
    """

    def __init__(
        self,
        initial_capital: Decimal,
        data_handler: DataHandler,
    ) -> None:
        """
        Initialize portfolio.

        Args:
            initial_capital: Starting cash amount
            data_handler: DataHandler for getting current prices
        """
        self.initial_capital = initial_capital
        self.current_cash = initial_capital
        self.data_handler = data_handler

        # Position tracking
        self.positions: Dict[str, Position] = {}

        # Trade history
        self.all_fills: List[FillEvent] = []

        # Equity curve
        self.equity_curve: List[EquityPoint] = []

        # Statistics
        self._peak_value = initial_capital
        self._max_drawdown = Decimal('0')

    def update_fill(self, fill: FillEvent) -> None:
        """
        Update portfolio based on a fill event.

        Handles position creation, update, and closing with proper
        PnL calculation using FIFO accounting.

        Args:
            fill: The fill event to process
        """
        self.all_fills.append(fill)

        symbol = fill.symbol
        fill_qty = fill.quantity
        fill_price = fill.fill_price
        commission = fill.commission

        # Determine signed quantity change
        if fill.side == 'BUY':
            qty_change = fill_qty
        else:  # SELL
            qty_change = -fill_qty

        if symbol not in self.positions:
            # Create new position
            self._create_position(fill, qty_change)
        else:
            # Update existing position
            self._update_position(fill, qty_change)

        # Update cash
        trade_value = Decimal(fill_qty) * fill_price
        if fill.side == 'BUY':
            self.current_cash -= (trade_value + commission)
        else:
            self.current_cash += (trade_value - commission)

    def _create_position(self, fill: FillEvent, qty_change: int) -> None:
        """Create a new position from a fill."""
        self.positions[fill.symbol] = Position(
            symbol=fill.symbol,
            quantity=qty_change,
            avg_entry_price=fill.fill_price,
            current_price=fill.fill_price,
            total_commission=fill.commission,
            entry_time=fill.timestamp,
            num_trades=1,
        )

    def _update_position(self, fill: FillEvent, qty_change: int) -> None:
        """Update an existing position with a fill."""
        pos = self.positions[fill.symbol]
        old_qty = pos.quantity
        new_qty = old_qty + qty_change

        # Case 1: Adding to position (same direction)
        if (old_qty > 0 and qty_change > 0) or (old_qty < 0 and qty_change < 0):
            # Update average entry price
            old_cost = Decimal(abs(old_qty)) * pos.avg_entry_price
            new_cost = Decimal(abs(qty_change)) * fill.fill_price
            total_cost = old_cost + new_cost
            pos.avg_entry_price = total_cost / Decimal(abs(new_qty))
            pos.quantity = new_qty
            pos.total_commission += fill.commission
            pos.num_trades += 1

        # Case 2: Reducing position (opposite direction, partial close)
        elif abs(qty_change) < abs(old_qty):
            # Realize PnL on closed portion
            closed_qty = abs(qty_change)
            self._realize_pnl(pos, closed_qty, fill.fill_price, fill.commission)
            pos.quantity = new_qty
            pos.total_commission += fill.commission
            pos.num_trades += 1

        # Case 3: Closing position exactly
        elif abs(qty_change) == abs(old_qty):
            # Realize all PnL and remove position
            closed_qty = abs(old_qty)
            self._realize_pnl(pos, closed_qty, fill.fill_price, fill.commission)
            pos.quantity = 0
            pos.total_commission += fill.commission
            pos.num_trades += 1

            # Remove closed position
            del self.positions[fill.symbol]

        # Case 4: Reversing position (close and open opposite)
        else:
            # First close existing position
            closed_qty = abs(old_qty)
            self._realize_pnl(pos, closed_qty, fill.fill_price, fill.commission)

            # Then open new position in opposite direction
            remaining_qty = abs(qty_change) - abs(old_qty)
            if qty_change > 0:
                pos.quantity = remaining_qty
            else:
                pos.quantity = -remaining_qty

            pos.avg_entry_price = fill.fill_price
            pos.entry_time = fill.timestamp
            pos.total_commission += fill.commission
            pos.num_trades += 1

    def _realize_pnl(
        self,
        position: Position,
        closed_qty: int,
        exit_price: Decimal,
        commission: Decimal
    ) -> None:
        """
        Calculate and record realized PnL for closed shares.

        Args:
            position: The position being closed
            closed_qty: Number of shares being closed
            exit_price: Price at which shares are closed
            commission: Commission for this trade
        """
        if position.quantity > 0:  # Closing long
            pnl_per_share = exit_price - position.avg_entry_price
        else:  # Closing short
            pnl_per_share = position.avg_entry_price - exit_price

        gross_pnl = Decimal(closed_qty) * pnl_per_share
        net_pnl = gross_pnl - commission

        position.realized_pnl += net_pnl

    def update_market_value(self, timestamp: datetime) -> None:
        """
        Update all position prices and record equity curve point.

        Called at the end of each bar to mark positions to market.

        Args:
            timestamp: Current simulation timestamp
        """
        total_unrealized = Decimal('0')
        total_realized = Decimal('0')
        positions_value = Decimal('0')

        for symbol, position in self.positions.items():
            # Get current market price
            current_price = self.data_handler.get_current_price(symbol)
            if current_price is not None:
                position.update_price(current_price)

            positions_value += position.market_value
            total_unrealized += position.unrealized_pnl
            total_realized += position.realized_pnl

        # Calculate total portfolio value
        total_value = self.current_cash + positions_value

        # Track peak and drawdown
        if total_value > self._peak_value:
            self._peak_value = total_value

        current_dd = (self._peak_value - total_value) / self._peak_value
        if current_dd > self._max_drawdown:
            self._max_drawdown = current_dd

        # Record equity curve point
        equity_point = EquityPoint(
            timestamp=timestamp,
            total_value=total_value,
            cash=self.current_cash,
            positions_value=positions_value,
            realized_pnl=total_realized,
            unrealized_pnl=total_unrealized,
        )
        self.equity_curve.append(equity_point)

    @property
    def total_value(self) -> Decimal:
        """Total portfolio value (cash + positions)."""
        positions_value = sum(pos.market_value for pos in self.positions.values())
        return self.current_cash + positions_value

    @property
    def total_pnl(self) -> Decimal:
        """Total PnL since inception."""
        return self.total_value - self.initial_capital

    @property
    def total_return_pct(self) -> float:
        """Total return as percentage."""
        if self.initial_capital == 0:
            return 0.0
        return float(self.total_pnl / self.initial_capital) * 100

    @property
    def realized_pnl(self) -> Decimal:
        """Total realized PnL across all positions."""
        return sum(pos.realized_pnl for pos in self.positions.values())

    @property
    def unrealized_pnl(self) -> Decimal:
        """Total unrealized PnL across all positions."""
        return sum(pos.unrealized_pnl for pos in self.positions.values())

    @property
    def gross_exposure(self) -> Decimal:
        """Gross exposure (sum of absolute position values)."""
        return sum(abs(pos.market_value) for pos in self.positions.values())

    @property
    def net_exposure(self) -> Decimal:
        """Net exposure (long - short)."""
        return sum(pos.market_value for pos in self.positions.values())

    @property
    def leverage(self) -> float:
        """Current leverage ratio."""
        if self.total_value == 0:
            return 0.0
        return float(self.gross_exposure / self.total_value)

    @property
    def max_drawdown(self) -> float:
        """Maximum drawdown observed."""
        return float(self._max_drawdown)

    @property
    def cash_ratio(self) -> float:
        """Ratio of cash to total portfolio value."""
        if self.total_value == 0:
            return 1.0
        return float(self.current_cash / self.total_value)

    def get_holdings(self) -> Dict[str, float]:
        """Get percentage allocation per holding."""
        total = self.total_value
        if total == 0:
            return {}
        return {
            symbol: float(pos.market_value / total)
            for symbol, pos in self.positions.items()
        }

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a symbol."""
        return self.positions.get(symbol)

    def has_position(self, symbol: str) -> bool:
        """Check if there is a position in a symbol."""
        return symbol in self.positions and self.positions[symbol].quantity != 0

    def get_position_size(self, symbol: str) -> int:
        """Get position size for a symbol (0 if no position)."""
        pos = self.positions.get(symbol)
        return pos.quantity if pos else 0

    def get_summary(self) -> Dict:
        """Get portfolio summary statistics."""
        return {
            'total_value': float(self.total_value),
            'cash': float(self.current_cash),
            'positions_value': float(self.total_value - self.current_cash),
            'total_pnl': float(self.total_pnl),
            'total_return_pct': self.total_return_pct,
            'realized_pnl': float(self.realized_pnl),
            'unrealized_pnl': float(self.unrealized_pnl),
            'gross_exposure': float(self.gross_exposure),
            'net_exposure': float(self.net_exposure),
            'leverage': self.leverage,
            'max_drawdown': self.max_drawdown,
            'num_positions': len(self.positions),
            'num_trades': len(self.all_fills),
        }

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"Portfolio(value=${float(self.total_value):,.2f}, "
            f"cash=${float(self.current_cash):,.2f}, "
            f"positions={len(self.positions)}, "
            f"pnl=${float(self.total_pnl):,.2f})"
        )
