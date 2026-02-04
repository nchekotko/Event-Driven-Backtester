"""
Momentum Trading Strategy.

Implements a trend-following strategy that goes long when
momentum is positive and short when negative.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from src.core.events import BarEvent, MarketEvent
from src.strategies.base import Strategy


class MomentumStrategy(Strategy):
    """
    Momentum strategy based on rolling returns.

    Goes LONG when N-period momentum exceeds positive threshold.
    Goes SHORT when N-period momentum falls below negative threshold.
    Exits when momentum crosses zero.

    Parameters:
        lookback: Number of periods for momentum calculation
        threshold: Minimum momentum for signal generation
        use_log_returns: Whether to use log returns (default True)
        exit_on_opposite: Whether to exit on opposite signal (default True)
    """

    def __init__(
        self,
        lookback: int = 20,
        threshold: float = 0.02,
        use_log_returns: bool = True,
        exit_on_opposite: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Initialize momentum strategy.

        Args:
            lookback: Lookback period for momentum calculation
            threshold: Momentum threshold for signal generation
            use_log_returns: Use log returns vs simple returns
            exit_on_opposite: Exit position on opposite signal
            **kwargs: Arguments passed to Strategy base class
        """
        super().__init__(**kwargs)
        self.lookback = lookback
        self.threshold = threshold
        self.use_log_returns = use_log_returns
        self.exit_on_opposite = exit_on_opposite

        # Track last signal per symbol to avoid duplicate signals
        self._last_signal: Dict[str, str] = {}

    def calculate_signals(self, event: MarketEvent) -> None:
        """Generate momentum signals from market events."""
        if not isinstance(event, BarEvent):
            return

        self.on_bar(event)

    def on_bar(self, event: BarEvent) -> None:
        """Process bar event and generate signal if appropriate."""
        symbol = event.symbol

        # Get historical prices
        bars = self.data.get_latest_bars(symbol, self.lookback + 1)

        if len(bars) < self.lookback + 1:
            return  # Not enough data

        # Calculate momentum
        prices = np.array([float(bar.close) for bar in bars])

        if self.use_log_returns:
            returns = np.diff(np.log(prices))
        else:
            returns = np.diff(prices) / prices[:-1]

        momentum = np.mean(returns)

        # Get current position
        current_pos = self.get_position(symbol)
        last_signal = self._last_signal.get(symbol, 'FLAT')

        # Generate signals based on momentum
        if momentum > self.threshold:
            # Strong positive momentum
            if current_pos <= 0 and last_signal != 'LONG':
                # Not long -> go long
                self._generate_long_signal(event, momentum)

        elif momentum < -self.threshold:
            # Strong negative momentum
            if current_pos >= 0 and last_signal != 'SHORT':
                # Not short -> go short
                self._generate_short_signal(event, momentum)

        else:
            # Momentum is weak, consider exiting
            if current_pos != 0 and abs(momentum) < self.threshold * 0.5:
                self._generate_exit_signal(event, momentum)

    def _generate_long_signal(self, event: BarEvent, momentum: float) -> None:
        """Generate a long signal."""
        # Calculate signal strength based on momentum magnitude
        strength = min(abs(momentum) / (self.threshold * 2), 1.0)

        self.generate_signal(
            symbol=event.symbol,
            signal_type='LONG',
            timestamp=event.timestamp,
            strength=strength,
            metadata={
                'momentum': momentum,
                'threshold': self.threshold,
                'lookback': self.lookback,
            }
        )
        self._last_signal[event.symbol] = 'LONG'

    def _generate_short_signal(self, event: BarEvent, momentum: float) -> None:
        """Generate a short signal."""
        strength = min(abs(momentum) / (self.threshold * 2), 1.0)

        self.generate_signal(
            symbol=event.symbol,
            signal_type='SHORT',
            timestamp=event.timestamp,
            strength=strength,
            metadata={
                'momentum': momentum,
                'threshold': self.threshold,
                'lookback': self.lookback,
            }
        )
        self._last_signal[event.symbol] = 'SHORT'

    def _generate_exit_signal(self, event: BarEvent, momentum: float) -> None:
        """Generate an exit signal."""
        current_pos = self.get_position(event.symbol)

        if current_pos > 0:
            signal_type = 'EXIT_LONG'
        elif current_pos < 0:
            signal_type = 'EXIT_SHORT'
        else:
            return

        self.generate_signal(
            symbol=event.symbol,
            signal_type=signal_type,
            timestamp=event.timestamp,
            strength=1.0,
            metadata={
                'momentum': momentum,
                'reason': 'momentum_decay',
            }
        )
        self._last_signal[event.symbol] = 'FLAT'

    def get_parameters(self) -> Dict[str, Any]:
        """Return strategy parameters."""
        return {
            'name': self.name,
            'lookback': self.lookback,
            'threshold': self.threshold,
            'use_log_returns': self.use_log_returns,
            'exit_on_opposite': self.exit_on_opposite,
        }

    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._last_signal.clear()


class DualMomentumStrategy(Strategy):
    """
    Dual momentum strategy combining absolute and relative momentum.

    Goes long only when:
    1. Absolute momentum is positive (asset > cash)
    2. Relative momentum is positive (asset > benchmark)

    Based on Gary Antonacci's dual momentum approach.
    """

    def __init__(
        self,
        lookback: int = 12,
        benchmark_symbol: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize dual momentum strategy.

        Args:
            lookback: Lookback period (typically months for monthly data)
            benchmark_symbol: Symbol to use as benchmark for relative momentum
            **kwargs: Arguments passed to Strategy base class
        """
        super().__init__(**kwargs)
        self.lookback = lookback
        self.benchmark_symbol = benchmark_symbol

        self._last_signal: Dict[str, str] = {}

    def calculate_signals(self, event: MarketEvent) -> None:
        """Generate dual momentum signals."""
        if not isinstance(event, BarEvent):
            return

        symbol = event.symbol

        # Skip benchmark in signal generation
        if symbol == self.benchmark_symbol:
            return

        # Get historical prices
        bars = self.data.get_latest_bars(symbol, self.lookback + 1)
        if len(bars) < self.lookback + 1:
            return

        # Calculate absolute momentum (vs start of period)
        prices = [float(bar.close) for bar in bars]
        abs_momentum = (prices[-1] - prices[0]) / prices[0]

        # Calculate relative momentum (vs benchmark)
        rel_momentum = 0.0
        if self.benchmark_symbol:
            bench_bars = self.data.get_latest_bars(self.benchmark_symbol, self.lookback + 1)
            if len(bench_bars) >= self.lookback + 1:
                bench_prices = [float(bar.close) for bar in bench_bars]
                bench_momentum = (bench_prices[-1] - bench_prices[0]) / bench_prices[0]
                rel_momentum = abs_momentum - bench_momentum

        # Generate signals
        current_pos = self.get_position(symbol)
        last_signal = self._last_signal.get(symbol, 'FLAT')

        if abs_momentum > 0 and rel_momentum > 0:
            # Both momentums positive -> go long
            if current_pos <= 0 and last_signal != 'LONG':
                strength = min((abs_momentum + rel_momentum) / 0.2, 1.0)
                self.generate_signal(
                    symbol=symbol,
                    signal_type='LONG',
                    timestamp=event.timestamp,
                    strength=strength,
                    metadata={
                        'abs_momentum': abs_momentum,
                        'rel_momentum': rel_momentum,
                    }
                )
                self._last_signal[symbol] = 'LONG'

        elif current_pos > 0:
            # Exit if either momentum turns negative
            self.generate_signal(
                symbol=symbol,
                signal_type='EXIT_LONG',
                timestamp=event.timestamp,
                strength=1.0,
                metadata={
                    'abs_momentum': abs_momentum,
                    'rel_momentum': rel_momentum,
                }
            )
            self._last_signal[symbol] = 'FLAT'

    def get_parameters(self) -> Dict[str, Any]:
        """Return strategy parameters."""
        return {
            'name': self.name,
            'lookback': self.lookback,
            'benchmark_symbol': self.benchmark_symbol,
        }
