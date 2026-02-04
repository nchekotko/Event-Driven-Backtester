"""
Mean Reversion Trading Strategies.

Implements strategies that profit from price reversals to the mean,
including Bollinger Bands and RSI-based approaches.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from src.core.events import BarEvent, MarketEvent
from src.strategies.base import Strategy


class MeanReversionStrategy(Strategy):
    """
    Bollinger Bands based mean reversion strategy.

    Goes LONG when price touches lower band (oversold).
    Goes SHORT when price touches upper band (overbought).
    Exits when price returns to middle band (SMA).

    Parameters:
        lookback: Period for SMA and standard deviation
        num_std: Number of standard deviations for bands
        exit_at_mean: Whether to exit at mean or wait for opposite band
    """

    def __init__(
        self,
        lookback: int = 20,
        num_std: float = 2.0,
        exit_at_mean: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Initialize mean reversion strategy.

        Args:
            lookback: Lookback period for Bollinger Bands
            num_std: Number of standard deviations for bands
            exit_at_mean: Exit at mean (True) or at opposite band (False)
            **kwargs: Arguments passed to Strategy base class
        """
        super().__init__(**kwargs)
        self.lookback = lookback
        self.num_std = num_std
        self.exit_at_mean = exit_at_mean

        self._last_signal: Dict[str, str] = {}
        self._entry_band: Dict[str, str] = {}  # Track which band triggered entry

    def calculate_signals(self, event: MarketEvent) -> None:
        """Generate mean reversion signals from market events."""
        if not isinstance(event, BarEvent):
            return

        self.on_bar(event)

    def on_bar(self, event: BarEvent) -> None:
        """Process bar event and generate signal if appropriate."""
        symbol = event.symbol

        # Get historical prices
        bars = self.data.get_latest_bars(symbol, self.lookback)

        if len(bars) < self.lookback:
            return

        # Calculate Bollinger Bands
        prices = np.array([float(bar.close) for bar in bars])
        sma = np.mean(prices)
        std = np.std(prices)

        upper_band = sma + self.num_std * std
        lower_band = sma - self.num_std * std

        current_price = float(event.close)
        z_score = (current_price - sma) / std if std > 0 else 0

        # Get current position
        current_pos = self.get_position(symbol)
        last_signal = self._last_signal.get(symbol, 'FLAT')

        # Entry signals
        if current_price <= lower_band and current_pos <= 0:
            # Price at or below lower band -> buy signal
            if last_signal != 'LONG':
                strength = min(abs(z_score) / self.num_std, 1.0)
                self.generate_signal(
                    symbol=symbol,
                    signal_type='LONG',
                    timestamp=event.timestamp,
                    strength=strength,
                    metadata={
                        'price': current_price,
                        'lower_band': lower_band,
                        'sma': sma,
                        'upper_band': upper_band,
                        'z_score': z_score,
                    }
                )
                self._last_signal[symbol] = 'LONG'
                self._entry_band[symbol] = 'lower'

        elif current_price >= upper_band and current_pos >= 0:
            # Price at or above upper band -> sell signal
            if last_signal != 'SHORT':
                strength = min(abs(z_score) / self.num_std, 1.0)
                self.generate_signal(
                    symbol=symbol,
                    signal_type='SHORT',
                    timestamp=event.timestamp,
                    strength=strength,
                    metadata={
                        'price': current_price,
                        'lower_band': lower_band,
                        'sma': sma,
                        'upper_band': upper_band,
                        'z_score': z_score,
                    }
                )
                self._last_signal[symbol] = 'SHORT'
                self._entry_band[symbol] = 'upper'

        # Exit signals
        elif current_pos != 0:
            should_exit = False

            if self.exit_at_mean:
                # Exit when price returns to SMA
                if current_pos > 0 and current_price >= sma:
                    should_exit = True
                elif current_pos < 0 and current_price <= sma:
                    should_exit = True
            else:
                # Exit at opposite band
                if current_pos > 0 and current_price >= upper_band:
                    should_exit = True
                elif current_pos < 0 and current_price <= lower_band:
                    should_exit = True

            if should_exit:
                signal_type = 'EXIT_LONG' if current_pos > 0 else 'EXIT_SHORT'
                self.generate_signal(
                    symbol=symbol,
                    signal_type=signal_type,
                    timestamp=event.timestamp,
                    strength=1.0,
                    metadata={
                        'price': current_price,
                        'sma': sma,
                        'reason': 'mean_reversion_complete',
                    }
                )
                self._last_signal[symbol] = 'FLAT'
                self._entry_band.pop(symbol, None)

    def get_parameters(self) -> Dict[str, Any]:
        """Return strategy parameters."""
        return {
            'name': self.name,
            'lookback': self.lookback,
            'num_std': self.num_std,
            'exit_at_mean': self.exit_at_mean,
        }

    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._last_signal.clear()
        self._entry_band.clear()


class RSIMeanReversionStrategy(Strategy):
    """
    RSI-based mean reversion strategy.

    Goes LONG when RSI is oversold (below lower threshold).
    Goes SHORT when RSI is overbought (above upper threshold).
    Exits when RSI returns to neutral zone.
    """

    def __init__(
        self,
        rsi_period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        exit_neutral: float = 50.0,
        **kwargs: Any,
    ) -> None:
        """
        Initialize RSI strategy.

        Args:
            rsi_period: Period for RSI calculation
            oversold: RSI level for oversold (buy signal)
            overbought: RSI level for overbought (sell signal)
            exit_neutral: RSI level for exit signals
            **kwargs: Arguments passed to Strategy base class
        """
        super().__init__(**kwargs)
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.exit_neutral = exit_neutral

        self._last_signal: Dict[str, str] = {}

    def calculate_signals(self, event: MarketEvent) -> None:
        """Generate RSI signals."""
        if not isinstance(event, BarEvent):
            return

        symbol = event.symbol

        # Get historical prices for RSI calculation
        bars = self.data.get_latest_bars(symbol, self.rsi_period + 1)

        if len(bars) < self.rsi_period + 1:
            return

        # Calculate RSI
        prices = np.array([float(bar.close) for bar in bars])
        rsi = self._calculate_rsi(prices)

        current_pos = self.get_position(symbol)
        last_signal = self._last_signal.get(symbol, 'FLAT')

        # Generate signals
        if rsi <= self.oversold and current_pos <= 0:
            if last_signal != 'LONG':
                # Strength inversely proportional to RSI (lower = stronger)
                strength = 1 - (rsi / self.oversold)
                self.generate_signal(
                    symbol=symbol,
                    signal_type='LONG',
                    timestamp=event.timestamp,
                    strength=strength,
                    metadata={'rsi': rsi, 'condition': 'oversold'}
                )
                self._last_signal[symbol] = 'LONG'

        elif rsi >= self.overbought and current_pos >= 0:
            if last_signal != 'SHORT':
                strength = (rsi - self.overbought) / (100 - self.overbought)
                self.generate_signal(
                    symbol=symbol,
                    signal_type='SHORT',
                    timestamp=event.timestamp,
                    strength=strength,
                    metadata={'rsi': rsi, 'condition': 'overbought'}
                )
                self._last_signal[symbol] = 'SHORT'

        # Exit signals at neutral
        elif current_pos != 0:
            if current_pos > 0 and rsi >= self.exit_neutral:
                self.generate_signal(
                    symbol=symbol,
                    signal_type='EXIT_LONG',
                    timestamp=event.timestamp,
                    strength=1.0,
                    metadata={'rsi': rsi}
                )
                self._last_signal[symbol] = 'FLAT'

            elif current_pos < 0 and rsi <= self.exit_neutral:
                self.generate_signal(
                    symbol=symbol,
                    signal_type='EXIT_SHORT',
                    timestamp=event.timestamp,
                    strength=1.0,
                    metadata={'rsi': rsi}
                )
                self._last_signal[symbol] = 'FLAT'

    def _calculate_rsi(self, prices: np.ndarray) -> float:
        """
        Calculate RSI from price array.

        Args:
            prices: Array of prices

        Returns:
            RSI value (0-100)
        """
        deltas = np.diff(prices)

        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def get_parameters(self) -> Dict[str, Any]:
        """Return strategy parameters."""
        return {
            'name': self.name,
            'rsi_period': self.rsi_period,
            'oversold': self.oversold,
            'overbought': self.overbought,
            'exit_neutral': self.exit_neutral,
        }


class StatisticalArbitrageStrategy(Strategy):
    """
    Pairs trading / statistical arbitrage strategy.

    Trades the spread between two cointegrated securities,
    going long the spread when it's below historical mean
    and short when above.
    """

    def __init__(
        self,
        symbol_a: str,
        symbol_b: str,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """
        Initialize stat arb strategy.

        Args:
            symbol_a: First symbol in pair
            symbol_b: Second symbol in pair
            lookback: Lookback for spread calculation
            entry_z: Z-score threshold for entry
            exit_z: Z-score threshold for exit
            **kwargs: Arguments passed to Strategy base class
        """
        super().__init__(**kwargs)
        self.symbol_a = symbol_a
        self.symbol_b = symbol_b
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

        self._in_trade = False
        self._trade_direction: Optional[str] = None

    def calculate_signals(self, event: MarketEvent) -> None:
        """Generate spread trading signals."""
        if not isinstance(event, BarEvent):
            return

        # Only generate signals on symbol_a events (to avoid double processing)
        if event.symbol != self.symbol_a:
            return

        # Get prices for both symbols
        bars_a = self.data.get_latest_bars(self.symbol_a, self.lookback)
        bars_b = self.data.get_latest_bars(self.symbol_b, self.lookback)

        if len(bars_a) < self.lookback or len(bars_b) < self.lookback:
            return

        # Calculate spread (log prices)
        prices_a = np.array([float(bar.close) for bar in bars_a])
        prices_b = np.array([float(bar.close) for bar in bars_b])

        # Simple spread: log(A) - log(B)
        spread = np.log(prices_a) - np.log(prices_b)

        # Calculate z-score
        spread_mean = np.mean(spread)
        spread_std = np.std(spread)

        if spread_std == 0:
            return

        current_spread = spread[-1]
        z_score = (current_spread - spread_mean) / spread_std

        # Generate signals
        if not self._in_trade:
            if z_score >= self.entry_z:
                # Spread is high -> short spread (short A, long B)
                self._generate_spread_entry(event, 'SHORT', z_score)

            elif z_score <= -self.entry_z:
                # Spread is low -> long spread (long A, short B)
                self._generate_spread_entry(event, 'LONG', z_score)

        else:
            # Check for exit
            if self._trade_direction == 'LONG' and z_score >= self.exit_z:
                self._generate_spread_exit(event, z_score)

            elif self._trade_direction == 'SHORT' and z_score <= self.exit_z:
                self._generate_spread_exit(event, z_score)

    def _generate_spread_entry(
        self,
        event: BarEvent,
        direction: str,
        z_score: float
    ) -> None:
        """Generate entry signals for both legs."""
        strength = min(abs(z_score) / (self.entry_z * 2), 1.0)

        if direction == 'LONG':
            # Long A, Short B
            self.generate_signal(
                symbol=self.symbol_a,
                signal_type='LONG',
                timestamp=event.timestamp,
                strength=strength,
                metadata={'z_score': z_score, 'strategy': 'stat_arb'}
            )
            self.generate_signal(
                symbol=self.symbol_b,
                signal_type='SHORT',
                timestamp=event.timestamp,
                strength=strength,
                metadata={'z_score': z_score, 'strategy': 'stat_arb'}
            )
        else:
            # Short A, Long B
            self.generate_signal(
                symbol=self.symbol_a,
                signal_type='SHORT',
                timestamp=event.timestamp,
                strength=strength,
                metadata={'z_score': z_score, 'strategy': 'stat_arb'}
            )
            self.generate_signal(
                symbol=self.symbol_b,
                signal_type='LONG',
                timestamp=event.timestamp,
                strength=strength,
                metadata={'z_score': z_score, 'strategy': 'stat_arb'}
            )

        self._in_trade = True
        self._trade_direction = direction

    def _generate_spread_exit(self, event: BarEvent, z_score: float) -> None:
        """Generate exit signals for both legs."""
        self.generate_signal(
            symbol=self.symbol_a,
            signal_type='EXIT',
            timestamp=event.timestamp,
            strength=1.0,
            metadata={'z_score': z_score}
        )
        self.generate_signal(
            symbol=self.symbol_b,
            signal_type='EXIT',
            timestamp=event.timestamp,
            strength=1.0,
            metadata={'z_score': z_score}
        )

        self._in_trade = False
        self._trade_direction = None

    def get_parameters(self) -> Dict[str, Any]:
        """Return strategy parameters."""
        return {
            'name': self.name,
            'symbol_a': self.symbol_a,
            'symbol_b': self.symbol_b,
            'lookback': self.lookback,
            'entry_z': self.entry_z,
            'exit_z': self.exit_z,
        }
