"""
Synthetic Data Generator for testing and development.

Generates realistic-looking OHLCV data using geometric Brownian motion
with configurable parameters for trend, volatility, and microstructure.
"""

import math
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Dict, Generator, List, Optional
from uuid import uuid4

import numpy as np
import pandas as pd

from src.core.events import BarEvent, MarketEvent
from src.data.base import DataHandler


class SyntheticDataGenerator(DataHandler):
    """
    Generates synthetic market data for testing.

    Uses geometric Brownian motion with optional:
    - Mean reversion
    - Volatility clustering (GARCH-like)
    - Fat tails
    - Intraday patterns
    """

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        bar_type: str = '1D',
        initial_prices: Optional[Dict[str, float]] = None,
        annual_drift: float = 0.05,
        annual_volatility: float = 0.20,
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize synthetic data generator.

        Args:
            symbols: List of symbols to generate
            start_date: Start date for data
            end_date: End date for data
            bar_type: Bar timeframe
            initial_prices: Initial prices per symbol (default: 100.0)
            annual_drift: Annualized drift (expected return)
            annual_volatility: Annualized volatility
            seed: Random seed for reproducibility
        """
        super().__init__()
        self.symbols_list = symbols or ['SYN']
        self.start_date = start_date or datetime(2020, 1, 1)
        self.end_date = end_date or datetime(2023, 12, 31)
        self.bar_type = bar_type
        self.initial_prices = initial_prices or {}
        self.annual_drift = annual_drift
        self.annual_volatility = annual_volatility

        if seed is not None:
            np.random.seed(seed)

        # Calculate daily parameters
        self._trading_days_per_year = 252
        self._daily_drift = annual_drift / self._trading_days_per_year
        self._daily_vol = annual_volatility / np.sqrt(self._trading_days_per_year)

        # Subscribe to symbols
        for symbol in self.symbols_list:
            self.subscribe(symbol)

    def subscribe(
        self,
        symbol: str,
        data_type: str = 'BAR',
        bar_type: Optional[str] = None,
        **kwargs
    ) -> None:
        """Subscribe to a symbol."""
        self._subscribed_symbols.add(symbol)
        self._bar_cache[symbol] = []
        self._current_indices[symbol] = -1

        # Set default initial price
        if symbol not in self.initial_prices:
            self.initial_prices[symbol] = 100.0

    def load_data(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> None:
        """Generate synthetic data for all subscribed symbols."""
        start = start_date or self.start_date
        end = end_date or self.end_date

        all_bars: List[BarEvent] = []

        for symbol in self._subscribed_symbols:
            bars = self._generate_symbol_data(symbol, start, end)
            self._bar_cache[symbol] = bars
            self._current_indices[symbol] = -1
            all_bars.extend(bars)

        # Sort by timestamp
        all_bars.sort(key=lambda x: (x.timestamp, x.symbol))
        self._all_events = all_bars
        self._event_index = 0
        self._is_loaded = True

        print(f"Generated {len(all_bars)} synthetic bars for {len(self._subscribed_symbols)} symbols")

    def _generate_symbol_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime
    ) -> List[BarEvent]:
        """Generate OHLCV data for a single symbol using GBM."""
        # Generate date range (trading days only)
        dates = self._generate_trading_dates(start_date, end_date)
        n_days = len(dates)

        if n_days == 0:
            return []

        # Generate returns using GBM
        dt = 1.0  # Daily
        z = np.random.standard_normal(n_days)

        # Add some fat tails
        z = np.where(
            np.random.random(n_days) < 0.05,
            z * 2.5,  # 5% chance of larger moves
            z
        )

        # Geometric Brownian Motion
        log_returns = (self._daily_drift - 0.5 * self._daily_vol ** 2) * dt + \
                     self._daily_vol * np.sqrt(dt) * z

        # Calculate prices
        initial_price = self.initial_prices.get(symbol, 100.0)
        log_prices = np.log(initial_price) + np.cumsum(log_returns)
        closes = np.exp(log_prices)

        # Generate OHLV from close prices
        bars = []
        for i, (date, close) in enumerate(zip(dates, closes)):
            # Generate intraday range (realistic OHLC)
            daily_range = self._daily_vol * close * np.abs(np.random.standard_normal())

            # Open is close of previous day + overnight gap
            if i == 0:
                open_price = initial_price
            else:
                overnight_gap = np.random.normal(0, self._daily_vol * 0.3) * closes[i-1]
                open_price = closes[i-1] + overnight_gap

            # High and low
            high = max(open_price, close) + daily_range * np.random.uniform(0.1, 0.5)
            low = min(open_price, close) - daily_range * np.random.uniform(0.1, 0.5)

            # Ensure OHLC consistency
            high = max(high, open_price, close)
            low = min(low, open_price, close)
            low = max(low, 0.01)  # Prevent negative prices

            # Generate volume (correlated with absolute return)
            base_volume = 1_000_000
            abs_return = abs(log_returns[i]) if i < len(log_returns) else 0
            volume_multiplier = 1 + abs_return * 50  # Higher vol = higher volume
            volume = int(base_volume * volume_multiplier * np.random.uniform(0.5, 1.5))

            bar = BarEvent(
                timestamp=date,
                event_id=uuid4(),
                symbol=symbol,
                open=Decimal(str(round(open_price, 2))),
                high=Decimal(str(round(high, 2))),
                low=Decimal(str(round(low, 2))),
                close=Decimal(str(round(close, 2))),
                volume=volume,
                bar_type=self.bar_type,
            )
            bars.append(bar)

        return bars

    def _generate_trading_dates(
        self,
        start_date: datetime,
        end_date: datetime
    ) -> List[datetime]:
        """Generate list of trading days (excluding weekends)."""
        dates = []
        current = start_date

        while current <= end_date:
            # Skip weekends
            if current.weekday() < 5:  # Monday = 0, Friday = 4
                dates.append(current)
            current += timedelta(days=1)

        return dates

    def get_latest_bar(self, symbol: str) -> Optional[BarEvent]:
        """Get the most recent bar for a symbol."""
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
        """Yield bars in chronological order."""
        if not hasattr(self, '_is_loaded') or not self._is_loaded:
            self.load_data()

        while self._event_index < len(self._all_events):
            bar = self._all_events[self._event_index]
            self._event_index += 1

            # Update current time
            self._current_time = bar.timestamp

            # Update symbol index
            symbol_bars = self._bar_cache[bar.symbol]
            for i, b in enumerate(symbol_bars):
                if b.timestamp == bar.timestamp:
                    self._current_indices[bar.symbol] = i
                    break

            yield bar

    def reset(self) -> None:
        """Reset the generator to the beginning."""
        self._event_index = 0
        self._current_time = None
        for symbol in self._current_indices:
            self._current_indices[symbol] = -1

    def to_dataframe(self, symbol: str) -> pd.DataFrame:
        """Convert generated data to a DataFrame."""
        if symbol not in self._bar_cache:
            return pd.DataFrame()

        bars = self._bar_cache[symbol]
        data = {
            'datetime': [b.timestamp for b in bars],
            'open': [float(b.open) for b in bars],
            'high': [float(b.high) for b in bars],
            'low': [float(b.low) for b in bars],
            'close': [float(b.close) for b in bars],
            'volume': [b.volume for b in bars],
        }

        df = pd.DataFrame(data)
        df.set_index('datetime', inplace=True)
        return df

    def save_to_csv(self, output_dir: str) -> None:
        """Save generated data to CSV files."""
        import os
        os.makedirs(output_dir, exist_ok=True)

        for symbol in self._subscribed_symbols:
            df = self.to_dataframe(symbol)
            filepath = os.path.join(output_dir, f"{symbol}.csv")
            df.to_csv(filepath)
            print(f"Saved {symbol} data to {filepath}")


class MeanRevertingGenerator(SyntheticDataGenerator):
    """
    Generates mean-reverting synthetic data (Ornstein-Uhlenbeck process).

    Useful for testing mean-reversion strategies.
    """

    def __init__(
        self,
        mean_reversion_speed: float = 0.1,
        long_term_mean: float = 100.0,
        **kwargs
    ) -> None:
        """
        Initialize mean-reverting generator.

        Args:
            mean_reversion_speed: Speed of mean reversion (theta)
            long_term_mean: Long-term mean price (mu)
            **kwargs: Additional arguments for parent class
        """
        super().__init__(**kwargs)
        self.theta = mean_reversion_speed
        self.mu = long_term_mean

    def _generate_symbol_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime
    ) -> List[BarEvent]:
        """Generate mean-reverting prices using OU process."""
        dates = self._generate_trading_dates(start_date, end_date)
        n_days = len(dates)

        if n_days == 0:
            return []

        # Ornstein-Uhlenbeck process
        dt = 1.0 / self._trading_days_per_year
        sigma = self.annual_volatility

        prices = np.zeros(n_days)
        prices[0] = self.initial_prices.get(symbol, self.mu)

        for i in range(1, n_days):
            dW = np.random.standard_normal() * np.sqrt(dt)
            prices[i] = prices[i-1] + self.theta * (self.mu - prices[i-1]) * dt + sigma * dW * prices[i-1]
            prices[i] = max(prices[i], 0.01)  # Prevent negative

        # Convert to bars
        bars = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            daily_range = sigma / np.sqrt(252) * close * np.abs(np.random.standard_normal())

            open_price = prices[i-1] if i > 0 else close
            high = max(open_price, close) + daily_range * 0.3
            low = min(open_price, close) - daily_range * 0.3
            low = max(low, 0.01)

            volume = int(1_000_000 * np.random.uniform(0.5, 1.5))

            bar = BarEvent(
                timestamp=date,
                event_id=uuid4(),
                symbol=symbol,
                open=Decimal(str(round(open_price, 2))),
                high=Decimal(str(round(high, 2))),
                low=Decimal(str(round(low, 2))),
                close=Decimal(str(round(close, 2))),
                volume=volume,
                bar_type=self.bar_type,
            )
            bars.append(bar)

        return bars
