"""
Commission Models for simulating trading costs.

Provides various commission structures from simple fixed costs
to complex tiered pricing like Interactive Brokers.
"""

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any, Dict


class CommissionModel(ABC):
    """
    Abstract base class for commission models.

    Commission models calculate the trading cost for a given
    trade size and price.
    """

    @abstractmethod
    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """
        Calculate commission for a trade.

        Args:
            quantity: Number of shares/contracts
            price: Price per share/contract
            **kwargs: Additional parameters (e.g., exchange)

        Returns:
            Commission amount
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class ZeroCommission(CommissionModel):
    """
    Zero commission model.

    Use for commission-free trading or when commission
    is negligible relative to strategy returns.
    """

    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """Return zero commission."""
        return Decimal('0')


class PerShareCommission(CommissionModel):
    """
    Fixed cost per share commission model.

    Common structure for US equities.
    """

    def __init__(
        self,
        cost_per_share: Decimal = Decimal('0.005'),
        min_commission: Decimal = Decimal('1.00'),
        max_commission: Decimal = Decimal('0'),  # 0 = no max
    ) -> None:
        """
        Initialize per-share commission model.

        Args:
            cost_per_share: Cost per share traded
            min_commission: Minimum commission per trade
            max_commission: Maximum commission per trade (0 = no max)
        """
        self.cost_per_share = cost_per_share
        self.min_commission = min_commission
        self.max_commission = max_commission

    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """Calculate per-share commission."""
        commission = Decimal(quantity) * self.cost_per_share

        # Apply minimum
        commission = max(commission, self.min_commission)

        # Apply maximum if set
        if self.max_commission > 0:
            commission = min(commission, self.max_commission)

        return commission

    def __repr__(self) -> str:
        return (
            f"PerShareCommission(cost={self.cost_per_share}, "
            f"min={self.min_commission})"
        )


class PercentageCommission(CommissionModel):
    """
    Percentage of trade value commission model.

    Common for forex and some international markets.
    """

    def __init__(
        self,
        percentage: Decimal = Decimal('0.001'),  # 0.1%
        min_commission: Decimal = Decimal('1.00'),
    ) -> None:
        """
        Initialize percentage commission model.

        Args:
            percentage: Commission as decimal (0.001 = 0.1%)
            min_commission: Minimum commission per trade
        """
        self.percentage = percentage
        self.min_commission = min_commission

    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """Calculate percentage-based commission."""
        trade_value = Decimal(quantity) * price
        commission = trade_value * self.percentage

        return max(commission, self.min_commission)

    def __repr__(self) -> str:
        return f"PercentageCommission(pct={float(self.percentage)*100:.3f}%)"


class TieredCommission(CommissionModel):
    """
    Volume-based tiered commission model.

    Lower rates for higher volumes.
    """

    def __init__(
        self,
        tiers: list[tuple[int, int, Decimal]] = None,
        min_commission: Decimal = Decimal('1.00'),
    ) -> None:
        """
        Initialize tiered commission model.

        Args:
            tiers: List of (min_qty, max_qty, rate) tuples
            min_commission: Minimum commission per trade
        """
        self.tiers = tiers or [
            (0, 10000, Decimal('0.0035')),
            (10000, 100000, Decimal('0.002')),
            (100000, float('inf'), Decimal('0.001')),
        ]
        self.min_commission = min_commission

    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """Calculate tiered commission based on quantity."""
        remaining = quantity
        commission = Decimal('0')

        for min_qty, max_qty, rate in self.tiers:
            if remaining <= 0:
                break

            tier_max = max_qty - min_qty
            tier_qty = min(remaining, tier_max)

            if remaining >= min_qty or commission == 0:
                commission += Decimal(tier_qty) * rate
                remaining -= tier_qty

        return max(commission, self.min_commission)

    def __repr__(self) -> str:
        return f"TieredCommission(tiers={len(self.tiers)})"


class IBCommission(CommissionModel):
    """
    Interactive Brokers commission model for US equities.

    Implements IB's tiered pricing structure.
    """

    def __init__(
        self,
        api_fee: Decimal = Decimal('0.0002'),
    ) -> None:
        """
        Initialize IB commission model.

        Args:
            api_fee: Additional API fee per share
        """
        self.api_fee = api_fee

        # IB tiered rates (as of 2024)
        self.tiers = [
            (0, 300000, Decimal('0.0035')),
            (300000, 3000000, Decimal('0.002')),
            (3000000, 20000000, Decimal('0.0015')),
            (20000000, 100000000, Decimal('0.001')),
            (100000000, float('inf'), Decimal('0.0005')),
        ]

        self.min_commission = Decimal('0.35')
        self.max_commission_pct = Decimal('0.01')  # 1% of trade value

    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """Calculate IB-style commission."""
        # Calculate tiered base commission
        commission = Decimal('0')

        for min_qty, max_qty, rate in self.tiers:
            if quantity > min_qty:
                tier_qty = min(quantity - min_qty, max_qty - min_qty)
                commission += Decimal(tier_qty) * rate

        # Add API fee
        commission += Decimal(quantity) * self.api_fee

        # Apply minimum
        commission = max(commission, self.min_commission)

        # Apply maximum (1% of trade value)
        trade_value = Decimal(quantity) * price
        max_comm = trade_value * self.max_commission_pct
        commission = min(commission, max_comm)

        return commission

    def __repr__(self) -> str:
        return "IBCommission()"


class FuturesCommission(CommissionModel):
    """
    Futures commission model.

    Per-contract pricing with exchange fees.
    """

    def __init__(
        self,
        commission_per_contract: Decimal = Decimal('2.25'),
        exchange_fee: Decimal = Decimal('1.25'),
        nfa_fee: Decimal = Decimal('0.02'),
    ) -> None:
        """
        Initialize futures commission model.

        Args:
            commission_per_contract: Broker commission per contract
            exchange_fee: Exchange fee per contract
            nfa_fee: NFA fee per contract
        """
        self.commission = commission_per_contract
        self.exchange_fee = exchange_fee
        self.nfa_fee = nfa_fee

    def calculate_commission(
        self,
        quantity: int,
        price: Decimal,
        **kwargs: Any
    ) -> Decimal:
        """Calculate futures commission."""
        total_per_contract = self.commission + self.exchange_fee + self.nfa_fee
        return Decimal(quantity) * total_per_contract

    def __repr__(self) -> str:
        total = self.commission + self.exchange_fee + self.nfa_fee
        return f"FuturesCommission(total={total}/contract)"
