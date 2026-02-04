"""Tests for portfolio management."""

import pytest
from datetime import datetime
from decimal import Decimal
from uuid import uuid4
from unittest.mock import Mock

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.events import FillEvent
from src.portfolio.portfolio import Portfolio, Position


class MockDataHandler:
    """Mock data handler for testing."""

    def __init__(self, prices: dict):
        self._prices = prices

    def get_current_price(self, symbol: str) -> Decimal:
        return Decimal(str(self._prices.get(symbol, 100)))


class TestPosition:
    """Tests for Position class."""

    def test_create_position(self):
        """Test creating a position."""
        pos = Position(
            symbol='AAPL',
            quantity=100,
            avg_entry_price=Decimal('150.00'),
            current_price=Decimal('155.00'),
        )

        assert pos.symbol == 'AAPL'
        assert pos.quantity == 100
        assert pos.is_long is True
        assert pos.is_short is False
        assert pos.is_flat is False

    def test_position_market_value(self):
        """Test position market value calculation."""
        pos = Position(
            symbol='AAPL',
            quantity=100,
            avg_entry_price=Decimal('150.00'),
            current_price=Decimal('155.00'),
        )

        assert pos.market_value == Decimal('15500.00')

    def test_position_cost_basis(self):
        """Test position cost basis calculation."""
        pos = Position(
            symbol='AAPL',
            quantity=100,
            avg_entry_price=Decimal('150.00'),
            current_price=Decimal('155.00'),
        )

        assert pos.cost_basis == Decimal('15000.00')

    def test_position_update_price(self):
        """Test updating position price."""
        pos = Position(
            symbol='AAPL',
            quantity=100,
            avg_entry_price=Decimal('150.00'),
            current_price=Decimal('150.00'),
        )

        pos.update_price(Decimal('160.00'))

        assert pos.current_price == Decimal('160.00')
        assert pos.unrealized_pnl == Decimal('1000.00')  # 100 * (160 - 150)

    def test_short_position_pnl(self):
        """Test PnL calculation for short positions."""
        pos = Position(
            symbol='AAPL',
            quantity=-100,  # Short
            avg_entry_price=Decimal('150.00'),
            current_price=Decimal('145.00'),
        )

        pos.update_price(Decimal('145.00'))

        # Short position profits when price falls
        assert pos.unrealized_pnl == Decimal('500.00')  # 100 * (150 - 145)


class TestPortfolio:
    """Tests for Portfolio class."""

    def test_create_portfolio(self):
        """Test creating a portfolio."""
        data_handler = MockDataHandler({'AAPL': 150})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        assert portfolio.initial_capital == Decimal('100000')
        assert portfolio.current_cash == Decimal('100000')
        assert portfolio.total_value == Decimal('100000')
        assert len(portfolio.positions) == 0

    def test_update_fill_buy(self):
        """Test processing a buy fill."""
        data_handler = MockDataHandler({'AAPL': 150})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        fill = FillEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            side='BUY',
            quantity=100,
            fill_price=Decimal('150.00'),
            commission=Decimal('5.00'),
        )

        portfolio.update_fill(fill)

        assert 'AAPL' in portfolio.positions
        assert portfolio.positions['AAPL'].quantity == 100
        assert portfolio.positions['AAPL'].avg_entry_price == Decimal('150.00')

        # Cash should be reduced
        expected_cash = Decimal('100000') - (100 * Decimal('150')) - Decimal('5')
        assert portfolio.current_cash == expected_cash

    def test_update_fill_sell(self):
        """Test processing a sell fill to close position."""
        data_handler = MockDataHandler({'AAPL': 160})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        # First buy
        buy_fill = FillEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            side='BUY',
            quantity=100,
            fill_price=Decimal('150.00'),
            commission=Decimal('5.00'),
        )
        portfolio.update_fill(buy_fill)

        # Then sell (close position)
        sell_fill = FillEvent(
            timestamp=datetime(2023, 1, 2),
            order_id=uuid4(),
            symbol='AAPL',
            side='SELL',
            quantity=100,
            fill_price=Decimal('160.00'),
            commission=Decimal('5.00'),
        )
        portfolio.update_fill(sell_fill)

        # Position should be closed
        assert 'AAPL' not in portfolio.positions

        # Should have profit
        # Bought: 100 * 150 + 5 = 15005
        # Sold: 100 * 160 - 5 = 15995
        # Net profit: 990

    def test_partial_close(self):
        """Test partially closing a position."""
        data_handler = MockDataHandler({'AAPL': 155})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        # Buy 100 shares
        buy_fill = FillEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            side='BUY',
            quantity=100,
            fill_price=Decimal('150.00'),
            commission=Decimal('0'),
        )
        portfolio.update_fill(buy_fill)

        # Sell 50 shares
        sell_fill = FillEvent(
            timestamp=datetime(2023, 1, 2),
            order_id=uuid4(),
            symbol='AAPL',
            side='SELL',
            quantity=50,
            fill_price=Decimal('155.00'),
            commission=Decimal('0'),
        )
        portfolio.update_fill(sell_fill)

        # Should have 50 shares remaining
        assert portfolio.positions['AAPL'].quantity == 50
        assert portfolio.positions['AAPL'].realized_pnl == Decimal('250.00')  # 50 * (155 - 150)

    def test_add_to_position(self):
        """Test adding to an existing position."""
        data_handler = MockDataHandler({'AAPL': 152})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        # First buy at 150
        fill1 = FillEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            side='BUY',
            quantity=100,
            fill_price=Decimal('150.00'),
            commission=Decimal('0'),
        )
        portfolio.update_fill(fill1)

        # Second buy at 152
        fill2 = FillEvent(
            timestamp=datetime(2023, 1, 2),
            order_id=uuid4(),
            symbol='AAPL',
            side='BUY',
            quantity=100,
            fill_price=Decimal('152.00'),
            commission=Decimal('0'),
        )
        portfolio.update_fill(fill2)

        # Should have 200 shares with average price of 151
        assert portfolio.positions['AAPL'].quantity == 200
        assert portfolio.positions['AAPL'].avg_entry_price == Decimal('151.00')

    def test_portfolio_metrics(self):
        """Test portfolio metric calculations."""
        data_handler = MockDataHandler({'AAPL': 160, 'GOOGL': 2800})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        # Buy AAPL
        fill1 = FillEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='AAPL',
            side='BUY',
            quantity=100,
            fill_price=Decimal('150.00'),
            commission=Decimal('0'),
        )
        portfolio.update_fill(fill1)

        # Buy GOOGL
        fill2 = FillEvent(
            timestamp=datetime(2023, 1, 1),
            order_id=uuid4(),
            symbol='GOOGL',
            side='BUY',
            quantity=10,
            fill_price=Decimal('2700.00'),
            commission=Decimal('0'),
        )
        portfolio.update_fill(fill2)

        # Update market values
        portfolio.update_market_value(datetime(2023, 1, 2))

        # Check metrics
        assert portfolio.gross_exposure > 0
        assert portfolio.leverage > 0
        assert len(portfolio.get_holdings()) == 2

    def test_get_summary(self):
        """Test getting portfolio summary."""
        data_handler = MockDataHandler({'AAPL': 150})
        portfolio = Portfolio(
            initial_capital=Decimal('100000'),
            data_handler=data_handler,
        )

        summary = portfolio.get_summary()

        assert 'total_value' in summary
        assert 'cash' in summary
        assert 'total_pnl' in summary
        assert 'num_positions' in summary
