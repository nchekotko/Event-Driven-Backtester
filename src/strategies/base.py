"""
Base Strategy Interface.

All trading strategies inherit from this base class and implement
the calculate_signals method to generate trading signals.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from src.core.events import (
    BarEvent,
    FillEvent,
    MarketEvent,
    SignalEvent,
    TickEvent,
)
from src.core.event_queue import EventQueue
from src.data.base import DataHandler
from src.portfolio.portfolio import Portfolio


class Strategy(ABC):
    """
    Abstract base class for all trading strategies.

    Strategies receive market events and generate signals based on
    their trading logic. They have access to:
    - Historical market data (via data_handler)
    - Current portfolio state (via portfolio)
    - Event queue for publishing signals

    Subclasses must implement:
    - calculate_signals(): Generate signals based on market events
    """

    def __init__(
        self,
        events: Optional[EventQueue] = None,
        data_handler: Optional[DataHandler] = None,
        portfolio: Optional[Portfolio] = None,
        name: Optional[str] = None,
    ) -> None:
        """
        Initialize strategy.

        Args:
            events: Event queue for publishing signals
            data_handler: Data handler for historical data
            portfolio: Portfolio for position information
            name: Strategy name (defaults to class name)
        """
        self.events = events
        self.data = data_handler
        self.portfolio = portfolio
        self.name = name or self.__class__.__name__

        # Position sizer (set by backtester or manually)
        self.position_sizer: Optional[Any] = None

        # Internal state
        self._signals_generated: int = 0
        self._last_signal_time: Optional[datetime] = None
        self._signal_history: List[SignalEvent] = []

    @abstractmethod
    def calculate_signals(self, event: MarketEvent) -> None:
        """
        Generate signals based on market event.

        This method is called for each market event (bar or tick).
        Implementations should analyze the event and generate
        SignalEvents when trading opportunities are identified.

        Args:
            event: The market event to process
        """
        pass

    def on_bar(self, event: BarEvent) -> None:
        """
        Hook for bar events.

        Override this method to add custom bar processing logic.
        Called automatically by calculate_signals dispatcher.

        Args:
            event: The bar event
        """
        pass

    def on_tick(self, event: TickEvent) -> None:
        """
        Hook for tick events.

        Override this method for tick-level strategies.

        Args:
            event: The tick event
        """
        pass

    def on_fill(self, event: FillEvent) -> None:
        """
        Hook called when an order is filled.

        Override to implement position-aware logic like
        trailing stops or profit taking.

        Args:
            event: The fill event
        """
        pass

    def on_signal(self, signal: SignalEvent) -> None:
        """
        Hook called when a signal is generated.

        Override for signal logging or filtering.

        Args:
            signal: The generated signal
        """
        pass

    def generate_signal(
        self,
        symbol: str,
        signal_type: str,
        timestamp: datetime,
        strength: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SignalEvent:
        """
        Helper method to create and publish a signal.

        Args:
            symbol: Symbol to trade
            signal_type: Type of signal ('LONG', 'SHORT', 'EXIT', etc.)
            timestamp: Signal timestamp
            strength: Signal strength (0.0 to 1.0)
            metadata: Additional signal metadata

        Returns:
            The created SignalEvent
        """
        signal = SignalEvent(
            timestamp=timestamp,
            event_id=uuid4(),
            symbol=symbol,
            signal_type=signal_type,
            strength=min(max(strength, 0.0), 1.0),
            metadata=metadata or {},
        )

        # Track signal
        self._signals_generated += 1
        self._last_signal_time = timestamp
        self._signal_history.append(signal)

        # Call hook
        self.on_signal(signal)

        # Publish to event queue
        if self.events:
            self.events.put(signal)

        return signal

    def get_position(self, symbol: str) -> int:
        """
        Get current position size for a symbol.

        Args:
            symbol: Symbol to check

        Returns:
            Position size (positive for long, negative for short, 0 for flat)
        """
        if self.portfolio is None:
            return 0
        return self.portfolio.get_position_size(symbol)

    def has_position(self, symbol: str) -> bool:
        """Check if there is an open position in a symbol."""
        return self.get_position(symbol) != 0

    def is_long(self, symbol: str) -> bool:
        """Check if currently long a symbol."""
        return self.get_position(symbol) > 0

    def is_short(self, symbol: str) -> bool:
        """Check if currently short a symbol."""
        return self.get_position(symbol) < 0

    def get_latest_price(self, symbol: str) -> Optional[float]:
        """Get the latest price for a symbol."""
        if self.data is None:
            return None
        price = self.data.get_current_price(symbol)
        return float(price) if price else None

    def get_historical_prices(
        self,
        symbol: str,
        n: int,
        field: str = 'close'
    ) -> List[float]:
        """
        Get historical prices for a symbol.

        Args:
            symbol: Symbol to get data for
            n: Number of bars
            field: Price field ('open', 'high', 'low', 'close')

        Returns:
            List of prices (oldest to newest)
        """
        if self.data is None:
            return []

        bars = self.data.get_latest_bars(symbol, n)
        return [float(getattr(bar, field)) for bar in bars]

    def get_returns(self, symbol: str, n: int) -> List[float]:
        """
        Calculate returns for a symbol.

        Args:
            symbol: Symbol to get returns for
            n: Number of return periods

        Returns:
            List of returns (oldest to newest)
        """
        prices = self.get_historical_prices(symbol, n + 1)
        if len(prices) < 2:
            return []

        returns = []
        for i in range(1, len(prices)):
            if prices[i - 1] != 0:
                ret = (prices[i] - prices[i - 1]) / prices[i - 1]
                returns.append(ret)
        return returns

    @property
    def signals_generated(self) -> int:
        """Number of signals generated by this strategy."""
        return self._signals_generated

    def reset(self) -> None:
        """Reset strategy state for a new backtest run."""
        self._signals_generated = 0
        self._last_signal_time = None
        self._signal_history.clear()

    def get_parameters(self) -> Dict[str, Any]:
        """
        Return strategy parameters for logging/serialization.

        Override to expose strategy-specific parameters.

        Returns:
            Dictionary of parameter names to values
        """
        return {'name': self.name}

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.name}(signals={self._signals_generated})"


class MultiSymbolStrategy(Strategy):
    """
    Base class for strategies that trade multiple symbols.

    Provides utilities for managing signals across multiple symbols
    and implementing portfolio-level logic.
    """

    def __init__(
        self,
        symbols: List[str],
        **kwargs: Any,
    ) -> None:
        """
        Initialize multi-symbol strategy.

        Args:
            symbols: List of symbols to trade
            **kwargs: Arguments passed to Strategy
        """
        super().__init__(**kwargs)
        self.symbols = symbols
        self._symbol_state: Dict[str, Dict[str, Any]] = {
            s: {} for s in symbols
        }

    def calculate_signals(self, event: MarketEvent) -> None:
        """Process market event for the relevant symbol."""
        if isinstance(event, BarEvent):
            if event.symbol in self.symbols:
                self.calculate_symbol_signal(event)

    @abstractmethod
    def calculate_symbol_signal(self, event: BarEvent) -> None:
        """
        Generate signal for a specific symbol.

        Args:
            event: Bar event for the symbol
        """
        pass

    def get_symbol_state(self, symbol: str) -> Dict[str, Any]:
        """Get internal state for a symbol."""
        return self._symbol_state.get(symbol, {})

    def set_symbol_state(self, symbol: str, key: str, value: Any) -> None:
        """Set internal state for a symbol."""
        if symbol not in self._symbol_state:
            self._symbol_state[symbol] = {}
        self._symbol_state[symbol][key] = value
