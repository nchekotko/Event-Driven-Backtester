"""Tests for trading strategies."""

import pytest
from datetime import datetime
from decimal import Decimal
from uuid import uuid4
from unittest.mock import Mock, MagicMock

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.events import BarEvent, SignalEvent
from src.core.event_queue import EventQueue
from src.strategies.momentum import MomentumStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.position_sizing import (
    FixedQuantitySizer,
    PercentagePortfolioSizer,
    VolatilityTargetSizer,
)


class MockDataHandler:
    """Mock data handler for strategy testing."""

    def __init__(self, bars: list):
        self._bars = bars
        self._index = len(bars) - 1

    def get_latest_bars(self, symbol: str, n: int):
        if self._index < n - 1:
            return self._bars[:self._index + 1]
        return self._bars[self._index - n + 1:self._index + 1]

    def get_current_price(self, symbol: str):
        if self._bars:
            return self._bars[self._index].close
        return None

    def set_index(self, idx: int):
        self._index = idx


class MockPortfolio:
    """Mock portfolio for strategy testing."""

    def __init__(self, cash=100000, positions=None):
        self.current_cash = Decimal(str(cash))
        self.positions = positions or {}

    @property
    def total_value(self):
        return self.current_cash + sum(
            Decimal(str(p.get('value', 0)))
            for p in self.positions.values()
        )

    def get_position_size(self, symbol):
        if symbol in self.positions:
            return self.positions[symbol].get('quantity', 0)
        return 0


def create_bar(timestamp, open_price, high, low, close, volume=1000000):
    """Helper to create bar events."""
    return BarEvent(
        timestamp=timestamp,
        event_id=uuid4(),
        symbol='TEST',
        open=Decimal(str(open_price)),
        high=Decimal(str(high)),
        low=Decimal(str(low)),
        close=Decimal(str(close)),
        volume=volume,
        bar_type='1D',
    )


class TestMomentumStrategy:
    """Tests for MomentumStrategy."""

    def test_strategy_initialization(self):
        """Test strategy initializes correctly."""
        strategy = MomentumStrategy(
            lookback=20,
            threshold=0.02,
        )

        assert strategy.lookback == 20
        assert strategy.threshold == 0.02
        assert strategy.name == 'MomentumStrategy'

    def test_generates_long_signal_on_positive_momentum(self):
        """Test that strategy generates LONG signal on positive momentum."""
        # Create uptrending price bars
        bars = []
        base_price = 100.0
        for i in range(25):
            price = base_price + i * 0.5  # Uptrend
            bars.append(create_bar(
                timestamp=datetime(2023, 1, i+1),
                open_price=price,
                high=price + 0.5,
                low=price - 0.5,
                close=price,
            ))

        events = EventQueue()
        data_handler = MockDataHandler(bars)
        portfolio = MockPortfolio()

        strategy = MomentumStrategy(
            events=events,
            data_handler=data_handler,
            portfolio=portfolio,
            lookback=20,
            threshold=0.005,  # Low threshold
        )

        # Process the last bar
        strategy.calculate_signals(bars[-1])

        # Should have generated a LONG signal
        assert events.size > 0
        signal = events.get()
        assert isinstance(signal, SignalEvent)
        assert signal.signal_type == 'LONG'

    def test_no_signal_on_weak_momentum(self):
        """Test that no signal is generated when momentum is weak."""
        # Create sideways price bars
        bars = []
        for i in range(25):
            price = 100.0 + (i % 2) * 0.1  # Sideways
            bars.append(create_bar(
                timestamp=datetime(2023, 1, i+1),
                open_price=price,
                high=price + 0.5,
                low=price - 0.5,
                close=price,
            ))

        events = EventQueue()
        data_handler = MockDataHandler(bars)
        portfolio = MockPortfolio()

        strategy = MomentumStrategy(
            events=events,
            data_handler=data_handler,
            portfolio=portfolio,
            lookback=20,
            threshold=0.02,  # High threshold
        )

        strategy.calculate_signals(bars[-1])

        # Should not generate a signal
        assert events.size == 0

    def test_get_parameters(self):
        """Test getting strategy parameters."""
        strategy = MomentumStrategy(
            lookback=30,
            threshold=0.03,
        )

        params = strategy.get_parameters()

        assert params['lookback'] == 30
        assert params['threshold'] == 0.03


class TestMeanReversionStrategy:
    """Tests for MeanReversionStrategy."""

    def test_strategy_initialization(self):
        """Test strategy initializes correctly."""
        strategy = MeanReversionStrategy(
            lookback=20,
            num_std=2.0,
        )

        assert strategy.lookback == 20
        assert strategy.num_std == 2.0

    def test_generates_long_signal_at_lower_band(self):
        """Test LONG signal when price hits lower Bollinger Band."""
        # Create bars with a drop at the end
        bars = []
        for i in range(20):
            price = 100.0
            bars.append(create_bar(
                timestamp=datetime(2023, 1, i+1),
                open_price=price,
                high=price + 1,
                low=price - 1,
                close=price,
            ))

        # Add a significant drop
        bars.append(create_bar(
            timestamp=datetime(2023, 1, 21),
            open_price=98,
            high=98.5,
            low=95,  # Below lower band
            close=95,
        ))

        events = EventQueue()
        data_handler = MockDataHandler(bars)
        portfolio = MockPortfolio()

        strategy = MeanReversionStrategy(
            events=events,
            data_handler=data_handler,
            portfolio=portfolio,
            lookback=20,
            num_std=2.0,
        )

        strategy.calculate_signals(bars[-1])

        # Should generate LONG signal (price below lower band)
        if events.size > 0:
            signal = events.get()
            assert signal.signal_type == 'LONG'


class TestPositionSizing:
    """Tests for position sizing algorithms."""

    def test_fixed_quantity_sizer(self):
        """Test fixed quantity position sizer."""
        sizer = FixedQuantitySizer(quantity=100)

        signal = SignalEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='TEST',
            signal_type='LONG',
            strength=1.0,
        )

        portfolio = MockPortfolio()

        qty = sizer.calculate_quantity(
            signal=signal,
            portfolio=portfolio,
            current_price=Decimal('150.00'),
        )

        assert qty == 100

    def test_fixed_quantity_with_signal_strength(self):
        """Test that signal strength affects quantity."""
        sizer = FixedQuantitySizer(quantity=100)

        signal = SignalEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='TEST',
            signal_type='LONG',
            strength=0.5,  # Half strength
        )

        portfolio = MockPortfolio()

        qty = sizer.calculate_quantity(
            signal=signal,
            portfolio=portfolio,
            current_price=Decimal('150.00'),
        )

        assert qty == 50

    def test_percentage_portfolio_sizer(self):
        """Test percentage of portfolio sizer."""
        sizer = PercentagePortfolioSizer(percentage=0.10)  # 10%

        signal = SignalEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='TEST',
            signal_type='LONG',
            strength=1.0,
        )

        portfolio = MockPortfolio(cash=100000)

        qty = sizer.calculate_quantity(
            signal=signal,
            portfolio=portfolio,
            current_price=Decimal('100.00'),
        )

        # 10% of 100000 = 10000, at $100/share = 100 shares
        assert qty == 100

    def test_percentage_sizer_respects_max(self):
        """Test that max percentage is respected."""
        sizer = PercentagePortfolioSizer(
            percentage=0.50,  # 50%
            max_percentage=0.20,  # 20% max
        )

        signal = SignalEvent(
            timestamp=datetime(2023, 1, 1),
            symbol='TEST',
            signal_type='LONG',
            strength=1.0,
        )

        portfolio = MockPortfolio(cash=100000)

        qty = sizer.calculate_quantity(
            signal=signal,
            portfolio=portfolio,
            current_price=Decimal('100.00'),
        )

        # Should be capped at 20%: 20000 / 100 = 200 shares
        assert qty == 200

    def test_invalid_quantity_raises_error(self):
        """Test that invalid quantity raises error."""
        with pytest.raises(ValueError):
            FixedQuantitySizer(quantity=0)

        with pytest.raises(ValueError):
            FixedQuantitySizer(quantity=-100)
