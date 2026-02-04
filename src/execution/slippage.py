"""
Slippage Models for simulating execution quality.

Slippage represents the difference between expected and actual
execution price due to market impact, timing, and liquidity.
"""

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any, Literal, Optional

import numpy as np

from src.core.events import OrderEvent


class SlippageModel(ABC):
    """
    Abstract base class for slippage models.

    Slippage models estimate the price impact of executing an order.
    """

    @abstractmethod
    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """
        Calculate price slippage for an order.

        Args:
            order: The order being executed
            market_price: Current market price
            market_volume: Trading volume in the current period
            **kwargs: Additional parameters

        Returns:
            Slippage amount (positive = adverse, negative = favorable)
        """
        pass


class ZeroSlippage(SlippageModel):
    """
    Zero slippage model.

    Use for large-cap liquid markets or when slippage
    is negligible relative to strategy returns.
    """

    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """Return zero slippage."""
        return Decimal('0')


class FixedSlippageModel(SlippageModel):
    """
    Fixed basis points slippage model.

    Applies a constant slippage regardless of order size.
    Simple but not realistic for larger orders.
    """

    def __init__(self, slippage_bps: float = 5.0) -> None:
        """
        Initialize fixed slippage model.

        Args:
            slippage_bps: Slippage in basis points (5 bps = 0.05%)
        """
        self.slippage_bps = slippage_bps

    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """Calculate fixed slippage."""
        slippage_factor = Decimal(str(self.slippage_bps / 10000))

        # Always adverse slippage
        slippage = market_price * slippage_factor

        return slippage

    def __repr__(self) -> str:
        return f"FixedSlippageModel(bps={self.slippage_bps})"


class VolumeSlippageModel(SlippageModel):
    """
    Volume-based slippage model.

    Slippage increases with order size relative to market volume.
    Uses a square-root market impact model.
    """

    def __init__(
        self,
        base_slippage_bps: float = 2.0,
        volume_factor: float = 0.1,
        max_participation: float = 0.05,
    ) -> None:
        """
        Initialize volume-based slippage model.

        Args:
            base_slippage_bps: Base slippage in basis points
            volume_factor: Impact scaling factor
            max_participation: Maximum participation rate
        """
        self.base_slippage_bps = base_slippage_bps
        self.volume_factor = volume_factor
        self.max_participation = max_participation

    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """Calculate volume-based slippage."""
        # Base slippage
        base = Decimal(str(self.base_slippage_bps / 10000)) * market_price

        # Participation rate
        if market_volume > 0:
            participation = order.quantity / market_volume
        else:
            participation = self.max_participation  # Assume high impact if no volume

        # Cap participation
        participation = min(participation, self.max_participation)

        # Square-root market impact
        # Impact = base + factor * sqrt(participation) * price
        impact = self.volume_factor * np.sqrt(participation)
        volume_slippage = market_price * Decimal(str(impact))

        total_slippage = base + volume_slippage

        return total_slippage

    def __repr__(self) -> str:
        return (
            f"VolumeSlippageModel(base_bps={self.base_slippage_bps}, "
            f"factor={self.volume_factor})"
        )


class MarketImpactModel(SlippageModel):
    """
    Almgren-Chriss market impact model.

    More sophisticated model that separates temporary and permanent
    market impact, accounting for order size and urgency.

    Reference: Almgren & Chriss (2000) "Optimal Execution of Portfolio Transactions"
    """

    def __init__(
        self,
        temporary_impact: float = 0.1,
        permanent_impact: float = 0.05,
        volatility: float = 0.02,
        adv_multiple: float = 390,  # Bars per day for 1-min data
    ) -> None:
        """
        Initialize Almgren-Chriss model.

        Args:
            temporary_impact: Temporary impact coefficient (eta)
            permanent_impact: Permanent impact coefficient (gamma)
            volatility: Daily volatility estimate
            adv_multiple: Multiplier to estimate ADV from bar volume
        """
        self.eta = temporary_impact
        self.gamma = permanent_impact
        self.volatility = volatility
        self.adv_multiple = adv_multiple

    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """Calculate Almgren-Chriss market impact."""
        # Estimate ADV from bar volume
        adv = market_volume * self.adv_multiple

        if adv == 0:
            # No liquidity - high impact
            return market_price * Decimal('0.01')  # 1% default

        # Participation rate
        participation = order.quantity / adv

        # Temporary impact (reverts after trade)
        # temp_impact = eta * sign(x) * |x|^0.6
        temp_impact = self.eta * np.sign(participation) * (abs(participation) ** 0.6)

        # Permanent impact (shifts market)
        # perm_impact = gamma * x
        perm_impact = self.gamma * participation

        # Total impact
        total_impact = temp_impact + perm_impact

        slippage = market_price * Decimal(str(abs(total_impact)))

        return slippage

    def __repr__(self) -> str:
        return f"MarketImpactModel(eta={self.eta}, gamma={self.gamma})"


class SpreadSlippageModel(SlippageModel):
    """
    Bid-ask spread based slippage model.

    Models slippage as crossing the spread for market orders.
    """

    def __init__(
        self,
        spread_bps: float = 10.0,
        spread_variability: float = 0.2,
    ) -> None:
        """
        Initialize spread-based slippage model.

        Args:
            spread_bps: Average bid-ask spread in basis points
            spread_variability: Random variability in spread (0-1)
        """
        self.spread_bps = spread_bps
        self.spread_variability = spread_variability

    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """Calculate spread-crossing slippage."""
        # Half spread (we cross from mid to bid or ask)
        half_spread_bps = self.spread_bps / 2

        # Add some randomness to spread
        spread_multiplier = 1.0 + (np.random.random() - 0.5) * 2 * self.spread_variability

        effective_spread_bps = half_spread_bps * spread_multiplier
        slippage = market_price * Decimal(str(effective_spread_bps / 10000))

        return slippage

    def __repr__(self) -> str:
        return f"SpreadSlippageModel(spread_bps={self.spread_bps})"


class CompositeSlippageModel(SlippageModel):
    """
    Composite slippage model combining multiple models.

    Useful for modeling complex execution scenarios.
    """

    def __init__(self, models: list[SlippageModel]) -> None:
        """
        Initialize composite model.

        Args:
            models: List of slippage models to combine
        """
        self.models = models

    def calculate_slippage(
        self,
        order: OrderEvent,
        market_price: Decimal,
        market_volume: int,
        **kwargs: Any
    ) -> Decimal:
        """Calculate combined slippage from all models."""
        total_slippage = Decimal('0')

        for model in self.models:
            total_slippage += model.calculate_slippage(
                order, market_price, market_volume, **kwargs
            )

        return total_slippage

    def __repr__(self) -> str:
        model_names = [m.__class__.__name__ for m in self.models]
        return f"CompositeSlippageModel({model_names})"
