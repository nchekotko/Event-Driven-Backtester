"""
Base DataHandler interface and common utilities.

The DataHandler is responsible for:
- Loading historical data from various sources
- Normalizing data to a consistent format
- Streaming data chronologically to the event queue
- Preventing look-ahead bias by only exposing past data
"""

from abc import ABC, abstractmethod
from datetime import datetime
from decimal import Decimal
from typing import Dict, Generator, List, Optional, Set

import pandas as pd

from src.core.events import BarEvent, MarketEvent


class DataHandler(ABC):
    """
    Abstract base class for all data handlers.

    Subclasses must implement methods for:
    - Subscribing to symbol data
    - Getting latest bars (respecting current simulation time)
    - Iterating through bars in chronological order
    """

    def __init__(self) -> None:
        """Initialize data handler."""
        self._subscribed_symbols: Set[str] = set()
        self._current_time: Optional[datetime] = None
        self._bar_cache: Dict[str, List[BarEvent]] = {}
        self._current_indices: Dict[str, int] = {}

    @abstractmethod
    def subscribe(
        self,
        symbol: str,
        data_type: str = 'BAR',
        bar_type: str = '1D',
        **kwargs
    ) -> None:
        """
        Subscribe to data for a symbol.

        Args:
            symbol: Trading symbol (e.g., 'AAPL')
            data_type: Type of data ('BAR', 'TICK', 'QUOTE')
            bar_type: Bar timeframe ('1min', '5min', '1D')
            **kwargs: Additional handler-specific parameters
        """
        pass

    @abstractmethod
    def load_data(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> None:
        """
        Load data for all subscribed symbols.

        Args:
            start_date: Start of data range
            end_date: End of data range
        """
        pass

    @abstractmethod
    def get_latest_bar(self, symbol: str) -> Optional[BarEvent]:
        """
        Get the most recent bar for a symbol.

        CRITICAL: Must only return bars up to current simulation time
        to prevent look-ahead bias.

        Args:
            symbol: Trading symbol

        Returns:
            Most recent BarEvent or None if no data available
        """
        pass

    @abstractmethod
    def get_latest_bars(self, symbol: str, n: int = 1) -> List[BarEvent]:
        """
        Get the N most recent bars for a symbol.

        Args:
            symbol: Trading symbol
            n: Number of bars to retrieve

        Returns:
            List of BarEvents (may be less than n if insufficient data)
        """
        pass

    @abstractmethod
    def update_bars(self) -> Generator[MarketEvent, None, None]:
        """
        Yield the next set of bars across all symbols.

        This method advances the simulation time and yields
        market events in chronological order.

        Yields:
            MarketEvent objects for each symbol update
        """
        pass

    def get_historical_data(
        self,
        symbol: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get historical data as a DataFrame for analysis.

        Note: This returns data up to current simulation time only.

        Args:
            symbol: Trading symbol
            start: Start datetime (optional)
            end: End datetime (optional, defaults to current time)

        Returns:
            DataFrame with OHLCV data
        """
        if symbol not in self._bar_cache:
            return pd.DataFrame()

        bars = self.get_latest_bars(symbol, n=len(self._bar_cache[symbol]))

        if not bars:
            return pd.DataFrame()

        # Convert to DataFrame
        data = {
            'timestamp': [b.timestamp for b in bars],
            'open': [float(b.open) for b in bars],
            'high': [float(b.high) for b in bars],
            'low': [float(b.low) for b in bars],
            'close': [float(b.close) for b in bars],
            'volume': [b.volume for b in bars],
        }

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)

        # Filter by date range if specified
        if start:
            df = df[df.index >= start]
        if end:
            df = df[df.index <= end]

        return df

    def get_current_price(self, symbol: str) -> Optional[Decimal]:
        """
        Get the current price for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            Current closing price or None
        """
        bar = self.get_latest_bar(symbol)
        return bar.close if bar else None

    @property
    def symbols(self) -> List[str]:
        """Return list of subscribed symbols."""
        return list(self._subscribed_symbols)

    @property
    def current_time(self) -> Optional[datetime]:
        """Return current simulation time."""
        return self._current_time

    def has_data(self, symbol: str) -> bool:
        """Check if data is available for a symbol."""
        return symbol in self._bar_cache and len(self._bar_cache[symbol]) > 0

    def get_data_range(self, symbol: str) -> tuple[Optional[datetime], Optional[datetime]]:
        """
        Get the date range of available data for a symbol.

        Returns:
            Tuple of (start_date, end_date) or (None, None)
        """
        if not self.has_data(symbol):
            return None, None

        bars = self._bar_cache[symbol]
        return bars[0].timestamp, bars[-1].timestamp


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


def validate_ohlcv_data(df: pd.DataFrame) -> None:
    """
    Validate OHLCV data for common issues.

    Args:
        df: DataFrame with OHLCV columns

    Raises:
        DataValidationError: If validation fails
    """
    required_columns = ['open', 'high', 'low', 'close', 'volume']

    # Check required columns
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    # Check for nulls
    null_counts = df[required_columns].isnull().sum()
    if null_counts.any():
        raise DataValidationError(f"Null values found: {null_counts[null_counts > 0].to_dict()}")

    # Check OHLC relationships
    invalid_high = df['high'] < df[['open', 'close']].max(axis=1)
    if invalid_high.any():
        raise DataValidationError(
            f"High < max(open, close) on {invalid_high.sum()} rows"
        )

    invalid_low = df['low'] > df[['open', 'close']].min(axis=1)
    if invalid_low.any():
        raise DataValidationError(
            f"Low > min(open, close) on {invalid_low.sum()} rows"
        )

    # Check for negative prices
    if (df[['open', 'high', 'low', 'close']] < 0).any().any():
        raise DataValidationError("Negative prices found")

    # Check for negative volume
    if (df['volume'] < 0).any():
        raise DataValidationError("Negative volume found")
