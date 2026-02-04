"""
CSV Data Handler for loading market data from CSV files.

Supports various CSV formats with configurable column mappings.
"""

import os
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional
from uuid import uuid4

import pandas as pd

from src.core.events import BarEvent, MarketEvent
from src.data.base import DataHandler, DataValidationError, validate_ohlcv_data


class CSVDataHandler(DataHandler):
    """
    Data handler that loads OHLCV data from CSV files.

    Expects one CSV file per symbol with columns for datetime and OHLCV.
    Column names are configurable via column_map.

    Example usage:
        handler = CSVDataHandler(
            data_dir='./data',
            symbols=['AAPL', 'GOOGL'],
            bar_type='1D'
        )
        handler.load_data(start_date=datetime(2020, 1, 1))
        for event in handler.update_bars():
            print(event)

    File naming convention:
        {data_dir}/{symbol}.csv or {data_dir}/{symbol}_{bar_type}.csv
    """

    # Default column name mappings
    DEFAULT_COLUMN_MAP = {
        'datetime': 'datetime',
        'date': 'datetime',
        'timestamp': 'datetime',
        'time': 'datetime',
        'open': 'open',
        'high': 'high',
        'low': 'low',
        'close': 'close',
        'adj_close': 'close',  # Prefer adjusted close if available
        'volume': 'volume',
        'vol': 'volume',
    }

    def __init__(
        self,
        data_dir: str,
        symbols: Optional[List[str]] = None,
        bar_type: str = '1D',
        column_map: Optional[Dict[str, str]] = None,
        date_format: Optional[str] = None,
        validate_data: bool = True,
    ) -> None:
        """
        Initialize CSV data handler.

        Args:
            data_dir: Directory containing CSV files
            symbols: List of symbols to load (optional, can add via subscribe)
            bar_type: Bar timeframe ('1min', '5min', '1D', etc.)
            column_map: Custom column name mappings
            date_format: Date format string for parsing (auto-detected if None)
            validate_data: Whether to validate OHLCV data
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.bar_type = bar_type
        self.column_map = {**self.DEFAULT_COLUMN_MAP, **(column_map or {})}
        self.date_format = date_format
        self.validate_data = validate_data

        # Subscribe to initial symbols
        if symbols:
            for symbol in symbols:
                self.subscribe(symbol)

        # Internal state for iteration
        self._all_events: List[BarEvent] = []
        self._event_index: int = 0
        self._is_loaded: bool = False

    def subscribe(
        self,
        symbol: str,
        data_type: str = 'BAR',
        bar_type: Optional[str] = None,
        **kwargs: Any
    ) -> None:
        """
        Subscribe to data for a symbol.

        Args:
            symbol: Trading symbol
            data_type: Type of data (only 'BAR' supported for CSV)
            bar_type: Override default bar type
            **kwargs: Ignored for CSV handler
        """
        if data_type != 'BAR':
            raise ValueError(f"CSVDataHandler only supports BAR data, got {data_type}")

        self._subscribed_symbols.add(symbol)
        self._bar_cache[symbol] = []
        self._current_indices[symbol] = -1

    def load_data(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> None:
        """
        Load data for all subscribed symbols from CSV files.

        Args:
            start_date: Start of data range
            end_date: End of data range
        """
        if not self._subscribed_symbols:
            raise ValueError("No symbols subscribed. Call subscribe() first.")

        all_bars: List[BarEvent] = []

        for symbol in self._subscribed_symbols:
            bars = self._load_symbol_data(symbol, start_date, end_date)
            self._bar_cache[symbol] = bars
            self._current_indices[symbol] = -1
            all_bars.extend(bars)

        # Sort all bars by timestamp for proper chronological iteration
        all_bars.sort(key=lambda x: (x.timestamp, x.symbol))
        self._all_events = all_bars
        self._event_index = 0
        self._is_loaded = True

        print(f"Loaded {len(all_bars)} bars for {len(self._subscribed_symbols)} symbols")

    def _load_symbol_data(
        self,
        symbol: str,
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> List[BarEvent]:
        """Load data for a single symbol."""
        # Try different file naming conventions
        possible_paths = [
            self.data_dir / f"{symbol}.csv",
            self.data_dir / f"{symbol.lower()}.csv",
            self.data_dir / f"{symbol}_{self.bar_type}.csv",
            self.data_dir / f"{symbol.lower()}_{self.bar_type}.csv",
        ]

        csv_path = None
        for path in possible_paths:
            if path.exists():
                csv_path = path
                break

        if csv_path is None:
            raise FileNotFoundError(
                f"No CSV file found for symbol {symbol}. "
                f"Tried: {[str(p) for p in possible_paths]}"
            )

        # Read CSV
        df = pd.read_csv(csv_path)

        # Normalize column names
        df = self._normalize_columns(df)

        # Parse datetime
        df = self._parse_datetime(df)

        # Sort by datetime
        df = df.sort_values('datetime').reset_index(drop=True)

        # Filter by date range
        if start_date:
            df = df[df['datetime'] >= start_date]
        if end_date:
            df = df[df['datetime'] <= end_date]

        # Validate data
        if self.validate_data:
            try:
                validate_ohlcv_data(df)
            except DataValidationError as e:
                print(f"Warning: Data validation failed for {symbol}: {e}")

        # Convert to BarEvents
        bars = []
        for _, row in df.iterrows():
            bar = BarEvent(
                timestamp=row['datetime'],
                event_id=uuid4(),
                symbol=symbol,
                open=Decimal(str(row['open'])),
                high=Decimal(str(row['high'])),
                low=Decimal(str(row['low'])),
                close=Decimal(str(row['close'])),
                volume=int(row['volume']),
                bar_type=self.bar_type,
            )
            bars.append(bar)

        return bars

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names using column_map."""
        # Lowercase all column names
        df.columns = df.columns.str.lower().str.strip()

        # Map columns to standard names
        rename_map = {}
        for col in df.columns:
            if col in self.column_map:
                standard_name = self.column_map[col]
                if standard_name not in rename_map.values():
                    rename_map[col] = standard_name

        df = df.rename(columns=rename_map)

        # Check for required columns
        required = {'datetime', 'open', 'high', 'low', 'close', 'volume'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns after normalization: {missing}")

        return df

    def _parse_datetime(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse datetime column."""
        if self.date_format:
            df['datetime'] = pd.to_datetime(df['datetime'], format=self.date_format)
        else:
            # Auto-detect format
            df['datetime'] = pd.to_datetime(df['datetime'], infer_datetime_format=True)

        return df

    def get_latest_bar(self, symbol: str) -> Optional[BarEvent]:
        """Get the most recent bar for a symbol (up to current simulation time)."""
        if symbol not in self._bar_cache:
            return None

        idx = self._current_indices.get(symbol, -1)
        if idx < 0:
            return None

        return self._bar_cache[symbol][idx]

    def get_latest_bars(self, symbol: str, n: int = 1) -> List[BarEvent]:
        """Get the N most recent bars for a symbol."""
        if symbol not in self._bar_cache:
            return []

        idx = self._current_indices.get(symbol, -1)
        if idx < 0:
            return []

        bars = self._bar_cache[symbol]
        start_idx = max(0, idx - n + 1)
        return bars[start_idx:idx + 1]

    def update_bars(self) -> Generator[MarketEvent, None, None]:
        """
        Yield bars in chronological order across all symbols.

        This is the main method for driving the backtest simulation.
        It advances the internal indices as bars are yielded.
        """
        if not self._is_loaded:
            raise RuntimeError("Data not loaded. Call load_data() first.")

        while self._event_index < len(self._all_events):
            bar = self._all_events[self._event_index]
            self._event_index += 1

            # Update current time and index for this symbol
            self._current_time = bar.timestamp
            symbol_bars = self._bar_cache[bar.symbol]

            # Find the index of this bar in the symbol's bar cache
            current_idx = self._current_indices[bar.symbol]
            if current_idx + 1 < len(symbol_bars) and symbol_bars[current_idx + 1] == bar:
                self._current_indices[bar.symbol] = current_idx + 1

            yield bar

    def reset(self) -> None:
        """Reset the data handler to the beginning."""
        self._event_index = 0
        self._current_time = None
        for symbol in self._current_indices:
            self._current_indices[symbol] = -1

    @property
    def is_exhausted(self) -> bool:
        """Check if all data has been consumed."""
        return self._event_index >= len(self._all_events)

    @property
    def progress(self) -> float:
        """Return progress through the data (0.0 to 1.0)."""
        if not self._all_events:
            return 0.0
        return self._event_index / len(self._all_events)


class MultiTimeframeCSVHandler(CSVDataHandler):
    """
    CSV handler that supports multiple timeframes.

    Ensures proper alignment: higher timeframe bars are only
    available after all constituent lower timeframe bars.
    """

    def __init__(
        self,
        data_dir: str,
        symbols: Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None,
        **kwargs: Any
    ) -> None:
        """
        Initialize multi-timeframe handler.

        Args:
            data_dir: Directory containing CSV files
            symbols: List of symbols
            timeframes: List of timeframes (e.g., ['1min', '5min', '1D'])
            **kwargs: Additional arguments passed to CSVDataHandler
        """
        super().__init__(data_dir, symbols, **kwargs)
        self.timeframes = timeframes or ['1D']
        self._timeframe_data: Dict[str, Dict[str, List[BarEvent]]] = {}

    def load_data(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> None:
        """Load data for all symbols and timeframes."""
        all_bars: List[BarEvent] = []

        for symbol in self._subscribed_symbols:
            for tf in self.timeframes:
                self.bar_type = tf
                try:
                    bars = self._load_symbol_data(symbol, start_date, end_date)

                    # Store by timeframe
                    if tf not in self._timeframe_data:
                        self._timeframe_data[tf] = {}
                    self._timeframe_data[tf][symbol] = bars

                    all_bars.extend(bars)
                except FileNotFoundError:
                    print(f"Warning: No data for {symbol} at {tf} timeframe")

        # Sort all bars
        all_bars.sort(key=lambda x: (x.timestamp, x.bar_type, x.symbol))
        self._all_events = all_bars
        self._event_index = 0
        self._is_loaded = True

    def get_latest_bars_tf(
        self,
        symbol: str,
        timeframe: str,
        n: int = 1
    ) -> List[BarEvent]:
        """Get latest bars for a specific timeframe."""
        if timeframe not in self._timeframe_data:
            return []
        if symbol not in self._timeframe_data[timeframe]:
            return []

        bars = self._timeframe_data[timeframe][symbol]

        # Find bars up to current time
        available = [b for b in bars if b.timestamp <= self._current_time]
        return available[-n:] if len(available) >= n else available
