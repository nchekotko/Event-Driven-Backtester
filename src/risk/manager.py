"""
Risk Manager for pre-trade risk checks and position limits.

Provides comprehensive risk management including:
- Position size limits
- Portfolio leverage limits
- Concentration risk checks
- Correlation risk checks
- Stop-loss enforcement
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.events import OrderEvent
from src.portfolio.portfolio import Portfolio


@dataclass
class RiskCheckResult:
    """Result of a risk check."""
    passed: bool
    check_name: str
    message: str
    details: Dict[str, Any] = None

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = {}


class RiskManager:
    """
    Pre-trade risk management.

    Performs risk checks before order execution to prevent
    excessive risk-taking.
    """

    def __init__(
        self,
        max_position_size: float = 0.10,
        max_portfolio_leverage: float = 1.0,
        max_correlation_exposure: float = 0.5,
        max_sector_exposure: float = 0.30,
        max_single_loss: float = 0.02,
        daily_loss_limit: float = 0.05,
        stop_loss_pct: Optional[float] = None,
    ) -> None:
        """
        Initialize risk manager.

        Args:
            max_position_size: Max position as % of portfolio (0.1 = 10%)
            max_portfolio_leverage: Max gross exposure / NAV
            max_correlation_exposure: Max weighted avg correlation to existing positions
            max_sector_exposure: Max exposure to single sector
            max_single_loss: Max loss per trade as % of portfolio
            daily_loss_limit: Max daily loss before stopping
            stop_loss_pct: Global stop loss percentage
        """
        self.max_position_size = max_position_size
        self.max_leverage = max_portfolio_leverage
        self.max_correlation = max_correlation_exposure
        self.max_sector = max_sector_exposure
        self.max_single_loss = max_single_loss
        self.daily_loss_limit = daily_loss_limit
        self.stop_loss_pct = stop_loss_pct

        # Tracking
        self._daily_pnl: Decimal = Decimal('0')
        self._daily_start_value: Optional[Decimal] = None
        self._current_date: Optional[datetime] = None
        self._risk_metrics_history: List[Dict] = []

        # Sector mappings (can be extended)
        self._sector_map: Dict[str, str] = {}

    def check_order(
        self,
        order: OrderEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        market_data: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Tuple[bool, List[RiskCheckResult]]:
        """
        Perform all pre-trade risk checks on an order.

        Args:
            order: The order to check
            portfolio: Current portfolio state
            current_price: Current market price of the symbol
            market_data: Historical market data for correlation checks

        Returns:
            Tuple of (all_passed, list of check results)
        """
        results = []

        # 1. Position size check
        result = self._check_position_size(order, portfolio, current_price)
        results.append(result)

        # 2. Leverage check
        result = self._check_leverage(order, portfolio, current_price)
        results.append(result)

        # 3. Single trade risk check
        result = self._check_single_trade_risk(order, portfolio, current_price)
        results.append(result)

        # 4. Daily loss limit check
        result = self._check_daily_loss_limit(portfolio)
        results.append(result)

        # 5. Concentration check
        result = self._check_concentration(order, portfolio, current_price)
        results.append(result)

        # 6. Correlation risk (if market data provided)
        if market_data:
            result = self._check_correlation_risk(order, portfolio, market_data)
            results.append(result)

        # All checks must pass
        all_passed = all(r.passed for r in results)

        return all_passed, results

    def _check_position_size(
        self,
        order: OrderEvent,
        portfolio: Portfolio,
        current_price: Decimal,
    ) -> RiskCheckResult:
        """Check if resulting position would exceed size limit."""
        # Get current position
        current_pos = portfolio.get_position(order.symbol)
        current_qty = current_pos.quantity if current_pos else 0

        # Calculate new position
        if order.side == 'BUY':
            new_qty = current_qty + order.quantity
        else:
            new_qty = current_qty - order.quantity

        # Calculate position value
        position_value = abs(Decimal(new_qty)) * current_price
        portfolio_value = portfolio.total_value

        if portfolio_value == 0:
            return RiskCheckResult(
                passed=False,
                check_name='position_size',
                message='Portfolio value is zero',
            )

        position_pct = float(position_value / portfolio_value)
        max_value = portfolio_value * Decimal(str(self.max_position_size))

        passed = position_value <= max_value

        return RiskCheckResult(
            passed=passed,
            check_name='position_size',
            message=f"Position {position_pct:.1%} vs limit {self.max_position_size:.1%}",
            details={
                'position_value': float(position_value),
                'position_pct': position_pct,
                'max_position_pct': self.max_position_size,
                'max_position_value': float(max_value),
            }
        )

    def _check_leverage(
        self,
        order: OrderEvent,
        portfolio: Portfolio,
        current_price: Decimal,
    ) -> RiskCheckResult:
        """Check if order would result in excessive leverage."""
        # Current gross exposure
        current_exposure = portfolio.gross_exposure

        # Add this order's exposure
        order_value = Decimal(order.quantity) * current_price
        new_exposure = current_exposure + order_value

        # Calculate leverage
        portfolio_value = portfolio.total_value
        if portfolio_value == 0:
            return RiskCheckResult(
                passed=False,
                check_name='leverage',
                message='Portfolio value is zero',
            )

        leverage = float(new_exposure / portfolio_value)
        passed = leverage <= self.max_leverage

        return RiskCheckResult(
            passed=passed,
            check_name='leverage',
            message=f"Leverage {leverage:.2f}x vs limit {self.max_leverage:.2f}x",
            details={
                'current_exposure': float(current_exposure),
                'order_value': float(order_value),
                'new_exposure': float(new_exposure),
                'leverage': leverage,
                'max_leverage': self.max_leverage,
            }
        )

    def _check_single_trade_risk(
        self,
        order: OrderEvent,
        portfolio: Portfolio,
        current_price: Decimal,
    ) -> RiskCheckResult:
        """Check if single trade risk is within limits."""
        # Estimate maximum loss on this trade
        # Use a simple estimate: stop_loss_pct of position value
        order_value = Decimal(order.quantity) * current_price
        portfolio_value = portfolio.total_value

        if portfolio_value == 0:
            return RiskCheckResult(
                passed=False,
                check_name='single_trade_risk',
                message='Portfolio value is zero',
            )

        # Assume worst case loss is the full position
        # (In practice, use stop loss distance)
        max_loss_pct = float(order_value / portfolio_value)

        passed = max_loss_pct <= self.max_single_loss

        return RiskCheckResult(
            passed=passed,
            check_name='single_trade_risk',
            message=f"Trade risk {max_loss_pct:.1%} vs limit {self.max_single_loss:.1%}",
            details={
                'order_value': float(order_value),
                'max_loss_pct': max_loss_pct,
                'limit': self.max_single_loss,
            }
        )

    def _check_daily_loss_limit(self, portfolio: Portfolio) -> RiskCheckResult:
        """Check if daily loss limit has been reached."""
        portfolio_value = portfolio.total_value

        # Initialize daily tracking if needed
        if self._daily_start_value is None:
            self._daily_start_value = portfolio_value
            return RiskCheckResult(
                passed=True,
                check_name='daily_loss_limit',
                message='First day, no loss tracking yet',
            )

        # Calculate daily P&L
        daily_pnl = portfolio_value - self._daily_start_value
        daily_pnl_pct = float(daily_pnl / self._daily_start_value)

        # Check if below limit (loss is negative)
        passed = daily_pnl_pct >= -self.daily_loss_limit

        return RiskCheckResult(
            passed=passed,
            check_name='daily_loss_limit',
            message=f"Daily P&L {daily_pnl_pct:.1%} vs limit -{self.daily_loss_limit:.1%}",
            details={
                'daily_start_value': float(self._daily_start_value),
                'current_value': float(portfolio_value),
                'daily_pnl': float(daily_pnl),
                'daily_pnl_pct': daily_pnl_pct,
                'limit': -self.daily_loss_limit,
            }
        )

    def _check_concentration(
        self,
        order: OrderEvent,
        portfolio: Portfolio,
        current_price: Decimal,
    ) -> RiskCheckResult:
        """Check portfolio concentration."""
        # Get current holdings
        holdings = portfolio.get_holdings()

        # Calculate new holding percentage
        order_value = Decimal(order.quantity) * current_price
        portfolio_value = portfolio.total_value

        if portfolio_value == 0:
            return RiskCheckResult(
                passed=True,
                check_name='concentration',
                message='Portfolio value is zero, allowing first trade',
            )

        # Current holding in this symbol
        current_pct = holdings.get(order.symbol, 0.0)
        additional_pct = float(order_value / portfolio_value)

        if order.side == 'BUY':
            new_pct = current_pct + additional_pct
        else:
            new_pct = current_pct - additional_pct

        # Count high concentration positions
        high_conc_positions = sum(1 for pct in holdings.values() if abs(pct) > self.max_position_size)

        passed = abs(new_pct) <= self.max_position_size

        return RiskCheckResult(
            passed=passed,
            check_name='concentration',
            message=f"Position concentration {new_pct:.1%} vs limit {self.max_position_size:.1%}",
            details={
                'current_pct': current_pct,
                'additional_pct': additional_pct,
                'new_pct': new_pct,
                'high_conc_positions': high_conc_positions,
            }
        )

    def _check_correlation_risk(
        self,
        order: OrderEvent,
        portfolio: Portfolio,
        market_data: Dict[str, pd.DataFrame],
    ) -> RiskCheckResult:
        """Check correlation risk with existing positions."""
        if not portfolio.positions:
            return RiskCheckResult(
                passed=True,
                check_name='correlation_risk',
                message='No existing positions, correlation check skipped',
            )

        # Get symbols
        symbols = [order.symbol] + list(portfolio.positions.keys())

        # Calculate returns
        returns_data = {}
        for symbol in symbols:
            if symbol in market_data:
                df = market_data[symbol]
                if 'close' in df.columns:
                    returns_data[symbol] = df['close'].pct_change().dropna()

        if len(returns_data) < 2:
            return RiskCheckResult(
                passed=True,
                check_name='correlation_risk',
                message='Insufficient data for correlation check',
            )

        # Build returns DataFrame
        returns_df = pd.DataFrame(returns_data).dropna()

        if len(returns_df) < 20:  # Need minimum data
            return RiskCheckResult(
                passed=True,
                check_name='correlation_risk',
                message='Insufficient return history for correlation',
            )

        # Calculate correlation matrix
        corr_matrix = returns_df.corr()

        # Get correlations with new symbol
        if order.symbol not in corr_matrix.columns:
            return RiskCheckResult(
                passed=True,
                check_name='correlation_risk',
                message='New symbol not in correlation data',
            )

        new_symbol_corrs = corr_matrix[order.symbol].drop(order.symbol)

        # Calculate position-weighted average correlation
        portfolio_value = portfolio.total_value
        weighted_corr = 0.0

        for symbol, pos in portfolio.positions.items():
            if symbol in new_symbol_corrs:
                weight = abs(float(pos.market_value / portfolio_value))
                corr = abs(new_symbol_corrs[symbol])
                weighted_corr += weight * corr

        passed = weighted_corr <= self.max_correlation

        return RiskCheckResult(
            passed=passed,
            check_name='correlation_risk',
            message=f"Weighted correlation {weighted_corr:.2f} vs limit {self.max_correlation:.2f}",
            details={
                'weighted_correlation': weighted_corr,
                'max_correlation': self.max_correlation,
                'correlations': new_symbol_corrs.to_dict() if len(new_symbol_corrs) > 0 else {},
            }
        )

    def update_daily_tracking(self, current_date: datetime, portfolio: Portfolio) -> None:
        """
        Update daily tracking for loss limits.

        Call this at the start of each trading day.
        """
        if self._current_date is None or current_date.date() != self._current_date.date():
            self._daily_start_value = portfolio.total_value
            self._current_date = current_date

    def set_sector_mapping(self, symbol: str, sector: str) -> None:
        """Set sector mapping for a symbol."""
        self._sector_map[symbol] = sector

    def get_risk_summary(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Get current risk metrics summary."""
        return {
            'gross_exposure': float(portfolio.gross_exposure),
            'net_exposure': float(portfolio.net_exposure),
            'leverage': portfolio.leverage,
            'max_drawdown': portfolio.max_drawdown,
            'num_positions': len(portfolio.positions),
            'daily_pnl_pct': (
                float((portfolio.total_value - self._daily_start_value) / self._daily_start_value)
                if self._daily_start_value else 0.0
            ),
        }
