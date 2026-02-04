"""
Position Sizing Module.

Provides various position sizing algorithms for risk management
and portfolio construction.
"""

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any, Dict, List, Optional

import numpy as np

from src.core.events import SignalEvent
from src.portfolio.portfolio import Portfolio


class PositionSizer(ABC):
    """
    Abstract base class for position sizing algorithms.

    Position sizers determine how many shares/contracts to trade
    based on the signal, portfolio state, and risk parameters.
    """

    @abstractmethod
    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Calculate position size for a signal.

        Args:
            signal: The trading signal
            portfolio: Current portfolio state
            current_price: Current price of the instrument
            risk_params: Additional risk parameters

        Returns:
            Number of shares/contracts to trade (always positive)
        """
        pass


class FixedQuantitySizer(PositionSizer):
    """
    Fixed quantity position sizer.

    Always trades a fixed number of shares regardless of
    portfolio size or volatility.
    """

    def __init__(self, quantity: int = 100) -> None:
        """
        Initialize fixed quantity sizer.

        Args:
            quantity: Fixed number of shares to trade
        """
        if quantity <= 0:
            raise ValueError("Quantity must be positive")
        self.quantity = quantity

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Return fixed quantity adjusted by signal strength."""
        return int(self.quantity * signal.strength)


class FixedValueSizer(PositionSizer):
    """
    Fixed dollar value position sizer.

    Trades a fixed dollar amount per position.
    """

    def __init__(self, value: Decimal = Decimal('10000')) -> None:
        """
        Initialize fixed value sizer.

        Args:
            value: Fixed dollar value per position
        """
        self.value = value

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Calculate quantity based on fixed value."""
        if current_price <= 0:
            return 0

        quantity = int(self.value * Decimal(str(signal.strength)) / current_price)
        return max(quantity, 0)


class PercentagePortfolioSizer(PositionSizer):
    """
    Percentage of portfolio position sizer.

    Sizes positions as a percentage of total portfolio value.
    """

    def __init__(
        self,
        percentage: float = 0.1,
        max_percentage: float = 0.25,
    ) -> None:
        """
        Initialize percentage portfolio sizer.

        Args:
            percentage: Target percentage of portfolio per position (0.1 = 10%)
            max_percentage: Maximum percentage allowed
        """
        if not 0 < percentage <= 1:
            raise ValueError("Percentage must be between 0 and 1")
        if not 0 < max_percentage <= 1:
            raise ValueError("Max percentage must be between 0 and 1")

        self.percentage = percentage
        self.max_percentage = max_percentage

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Calculate quantity as percentage of portfolio."""
        if current_price <= 0:
            return 0

        portfolio_value = portfolio.total_value

        # Apply signal strength to percentage
        effective_pct = self.percentage * signal.strength
        effective_pct = min(effective_pct, self.max_percentage)

        # Calculate position value
        position_value = portfolio_value * Decimal(str(effective_pct))

        # Calculate quantity
        quantity = int(position_value / current_price)
        return max(quantity, 0)


class VolatilityTargetSizer(PositionSizer):
    """
    Volatility target position sizer.

    Sizes positions to achieve a target volatility contribution,
    inversely proportional to asset volatility.

    Higher volatility assets get smaller positions.
    """

    def __init__(
        self,
        target_volatility: float = 0.15,
        lookback_period: int = 20,
        annualization_factor: float = 252,
        max_position_pct: float = 0.25,
    ) -> None:
        """
        Initialize volatility target sizer.

        Args:
            target_volatility: Target annualized portfolio volatility
            lookback_period: Period for volatility calculation
            annualization_factor: Trading days per year
            max_position_pct: Maximum position as % of portfolio
        """
        self.target_vol = target_volatility
        self.lookback = lookback_period
        self.annualization = annualization_factor
        self.max_position_pct = max_position_pct

        # Cache for volatility calculations
        self._vol_cache: Dict[str, float] = {}

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Calculate quantity based on volatility targeting."""
        if current_price <= 0:
            return 0

        # Get historical returns from risk_params or use default vol
        returns = risk_params.get('returns', []) if risk_params else []

        if len(returns) >= self.lookback:
            # Calculate realized volatility
            vol = np.std(returns[-self.lookback:]) * np.sqrt(self.annualization)
        else:
            # Use default volatility if insufficient data
            vol = 0.20  # 20% default

        if vol == 0:
            vol = 0.01  # Minimum volatility

        portfolio_value = float(portfolio.total_value)
        price = float(current_price)

        # Position = (Target Vol * Portfolio Value) / (Asset Vol * Price)
        position_value = (self.target_vol * portfolio_value * signal.strength) / vol

        # Apply maximum position constraint
        max_value = portfolio_value * self.max_position_pct
        position_value = min(position_value, max_value)

        quantity = int(position_value / price)
        return max(quantity, 0)

    def update_volatility(self, symbol: str, returns: List[float]) -> float:
        """
        Calculate and cache volatility for a symbol.

        Args:
            symbol: Symbol to calculate for
            returns: Historical returns

        Returns:
            Annualized volatility
        """
        if len(returns) >= self.lookback:
            vol = np.std(returns[-self.lookback:]) * np.sqrt(self.annualization)
        else:
            vol = 0.20

        self._vol_cache[symbol] = vol
        return vol


class RiskParitySizer(PositionSizer):
    """
    Risk parity position sizer.

    Sizes positions so each contributes equally to portfolio risk.
    Useful for multi-asset portfolios.
    """

    def __init__(
        self,
        target_risk_per_position: float = 0.02,
        lookback_period: int = 20,
    ) -> None:
        """
        Initialize risk parity sizer.

        Args:
            target_risk_per_position: Target risk contribution per position
            lookback_period: Period for volatility calculation
        """
        self.target_risk = target_risk_per_position
        self.lookback = lookback_period

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Calculate quantity for risk parity."""
        if current_price <= 0:
            return 0

        # Get volatility from risk_params
        volatility = risk_params.get('volatility', 0.20) if risk_params else 0.20

        if volatility == 0:
            volatility = 0.01

        portfolio_value = float(portfolio.total_value)
        price = float(current_price)

        # Risk contribution = weight * volatility
        # target_risk = weight * volatility
        # weight = target_risk / volatility
        weight = (self.target_risk * signal.strength) / volatility

        # Position value
        position_value = portfolio_value * weight
        quantity = int(position_value / price)

        return max(quantity, 0)


class KellyPositionSizer(PositionSizer):
    """
    Kelly Criterion position sizer.

    Uses the Kelly formula to size positions based on
    win rate and average win/loss ratio.

    f* = (bp - q) / b

    where:
    - f* = fraction of portfolio to bet
    - b = odds (avg win / avg loss)
    - p = probability of winning
    - q = probability of losing (1 - p)
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,
        min_trades_required: int = 30,
        default_kelly: float = 0.1,
        max_position_pct: float = 0.25,
    ) -> None:
        """
        Initialize Kelly position sizer.

        Args:
            kelly_fraction: Fraction of Kelly to use (e.g., 0.25 = quarter Kelly)
            min_trades_required: Minimum trades needed to calculate Kelly
            default_kelly: Default Kelly fraction if insufficient trades
            max_position_pct: Maximum position as % of portfolio
        """
        self.kelly_fraction = kelly_fraction
        self.min_trades = min_trades_required
        self.default_kelly = default_kelly
        self.max_position_pct = max_position_pct

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Calculate quantity using Kelly Criterion."""
        if current_price <= 0:
            return 0

        # Get trade history from risk_params
        trade_pnls = risk_params.get('trade_pnls', []) if risk_params else []

        if len(trade_pnls) >= self.min_trades:
            kelly = self._calculate_kelly(trade_pnls)
        else:
            kelly = self.default_kelly

        # Apply fractional Kelly
        kelly = kelly * self.kelly_fraction * signal.strength

        # Clamp to maximum position
        kelly = min(max(kelly, 0), self.max_position_pct)

        portfolio_value = float(portfolio.total_value)
        price = float(current_price)

        position_value = portfolio_value * kelly
        quantity = int(position_value / price)

        return max(quantity, 0)

    def _calculate_kelly(self, trade_pnls: List[float]) -> float:
        """
        Calculate Kelly fraction from trade history.

        Args:
            trade_pnls: List of trade PnLs

        Returns:
            Kelly fraction (can be negative if should avoid trading)
        """
        if not trade_pnls:
            return 0.0

        wins = [p for p in trade_pnls if p > 0]
        losses = [p for p in trade_pnls if p < 0]

        if not losses:
            return self.max_position_pct  # All wins

        if not wins:
            return 0.0  # All losses

        # Win probability
        p = len(wins) / len(trade_pnls)
        q = 1 - p

        # Odds ratio (average win / average loss)
        avg_win = np.mean(wins)
        avg_loss = abs(np.mean(losses))

        if avg_loss == 0:
            return self.max_position_pct

        b = avg_win / avg_loss

        # Kelly formula
        kelly = (b * p - q) / b

        return kelly


class ATRPositionSizer(PositionSizer):
    """
    ATR-based position sizer.

    Uses Average True Range to size positions, risking
    a fixed amount per ATR unit.
    """

    def __init__(
        self,
        risk_per_trade: float = 0.01,
        atr_multiplier: float = 2.0,
        atr_period: int = 14,
    ) -> None:
        """
        Initialize ATR position sizer.

        Args:
            risk_per_trade: Percentage of portfolio to risk per trade
            atr_multiplier: ATR multiplier for stop distance
            atr_period: Period for ATR calculation
        """
        self.risk_per_trade = risk_per_trade
        self.atr_multiplier = atr_multiplier
        self.atr_period = atr_period

    def calculate_quantity(
        self,
        signal: SignalEvent,
        portfolio: Portfolio,
        current_price: Decimal,
        risk_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Calculate quantity based on ATR."""
        if current_price <= 0:
            return 0

        # Get ATR from risk_params
        atr = risk_params.get('atr', 0) if risk_params else 0

        if atr == 0:
            # Estimate ATR as 2% of price if not provided
            atr = float(current_price) * 0.02

        portfolio_value = float(portfolio.total_value)
        price = float(current_price)

        # Risk amount = portfolio * risk_per_trade
        risk_amount = portfolio_value * self.risk_per_trade * signal.strength

        # Stop distance = ATR * multiplier
        stop_distance = atr * self.atr_multiplier

        if stop_distance == 0:
            return 0

        # Quantity = Risk Amount / Stop Distance
        quantity = int(risk_amount / stop_distance)

        return max(quantity, 0)
