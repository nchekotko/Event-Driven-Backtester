"""
Risk Metrics calculations for portfolio analysis.

Provides comprehensive risk metrics including:
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Value at Risk (VaR)
- Conditional VaR (CVaR / Expected Shortfall)
- Calmar Ratio
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class DrawdownInfo:
    """Information about a drawdown period."""
    start_date: datetime
    end_date: datetime
    recovery_date: Optional[datetime]
    depth: float  # As positive percentage
    duration_days: int
    recovery_days: Optional[int]


class RiskMetrics:
    """
    Calculate portfolio risk metrics from returns or equity curve.

    All volatility and return metrics are annualized by default.
    """

    DEFAULT_RISK_FREE_RATE = 0.02  # 2% annual
    DEFAULT_TRADING_DAYS = 252

    @staticmethod
    def calculate_returns(equity_curve: pd.Series) -> pd.Series:
        """
        Calculate returns from equity curve.

        Args:
            equity_curve: Time series of portfolio values

        Returns:
            Series of percentage returns
        """
        return equity_curve.pct_change().dropna()

    @staticmethod
    def calculate_log_returns(equity_curve: pd.Series) -> pd.Series:
        """
        Calculate log returns from equity curve.

        Args:
            equity_curve: Time series of portfolio values

        Returns:
            Series of log returns
        """
        return np.log(equity_curve / equity_curve.shift(1)).dropna()

    @staticmethod
    def annualized_return(
        returns: pd.Series,
        trading_days: int = DEFAULT_TRADING_DAYS
    ) -> float:
        """
        Calculate annualized return.

        Args:
            returns: Series of returns
            trading_days: Trading days per year

        Returns:
            Annualized return
        """
        if len(returns) == 0:
            return 0.0

        # Compound returns
        total_return = (1 + returns).prod() - 1

        # Annualize
        n_periods = len(returns)
        years = n_periods / trading_days

        if years == 0:
            return 0.0

        annualized = (1 + total_return) ** (1 / years) - 1
        return annualized

    @staticmethod
    def annualized_volatility(
        returns: pd.Series,
        trading_days: int = DEFAULT_TRADING_DAYS
    ) -> float:
        """
        Calculate annualized volatility (standard deviation).

        Args:
            returns: Series of returns
            trading_days: Trading days per year

        Returns:
            Annualized volatility
        """
        if len(returns) == 0:
            return 0.0

        return returns.std() * np.sqrt(trading_days)

    @staticmethod
    def sharpe_ratio(
        returns: pd.Series,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        trading_days: int = DEFAULT_TRADING_DAYS
    ) -> float:
        """
        Calculate annualized Sharpe ratio.

        Sharpe = (Return - Risk Free Rate) / Volatility

        Args:
            returns: Series of returns
            risk_free_rate: Annual risk-free rate
            trading_days: Trading days per year

        Returns:
            Sharpe ratio
        """
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / trading_days
        vol = returns.std()

        if vol == 0:
            return 0.0

        sharpe = np.sqrt(trading_days) * excess_returns.mean() / vol
        return sharpe

    @staticmethod
    def sortino_ratio(
        returns: pd.Series,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        trading_days: int = DEFAULT_TRADING_DAYS
    ) -> float:
        """
        Calculate annualized Sortino ratio.

        Uses downside deviation instead of total volatility.

        Args:
            returns: Series of returns
            risk_free_rate: Annual risk-free rate
            trading_days: Trading days per year

        Returns:
            Sortino ratio
        """
        if len(returns) == 0:
            return 0.0

        daily_rf = risk_free_rate / trading_days
        excess_returns = returns - daily_rf

        # Downside returns only
        downside_returns = excess_returns[excess_returns < 0]

        if len(downside_returns) == 0:
            return np.inf if excess_returns.mean() > 0 else 0.0

        downside_std = np.sqrt((downside_returns ** 2).mean())

        if downside_std == 0:
            return 0.0

        sortino = np.sqrt(trading_days) * excess_returns.mean() / downside_std
        return sortino

    @staticmethod
    def max_drawdown(equity_curve: pd.Series) -> Tuple[float, int]:
        """
        Calculate maximum drawdown and its duration.

        Args:
            equity_curve: Time series of portfolio values

        Returns:
            Tuple of (max_drawdown as positive %, duration in periods)
        """
        if len(equity_curve) == 0:
            return 0.0, 0

        # Running maximum
        cumulative_max = equity_curve.cummax()

        # Drawdown series
        drawdown = (equity_curve - cumulative_max) / cumulative_max

        # Maximum drawdown
        max_dd = abs(drawdown.min())

        # Duration calculation
        is_drawdown = drawdown < 0
        if not is_drawdown.any():
            return 0.0, 0

        # Find longest drawdown period
        dd_groups = (is_drawdown != is_drawdown.shift()).cumsum()
        dd_durations = is_drawdown.groupby(dd_groups).sum()
        max_duration = int(dd_durations.max()) if len(dd_durations) > 0 else 0

        return max_dd, max_duration

    @staticmethod
    def drawdown_analysis(equity_curve: pd.Series) -> List[DrawdownInfo]:
        """
        Detailed analysis of all drawdown periods.

        Args:
            equity_curve: Time series of portfolio values

        Returns:
            List of DrawdownInfo objects for each drawdown
        """
        if len(equity_curve) == 0:
            return []

        cumulative_max = equity_curve.cummax()
        drawdown = (equity_curve - cumulative_max) / cumulative_max

        # Identify drawdown periods
        is_dd = drawdown < 0
        dd_groups = (is_dd != is_dd.shift()).cumsum()

        drawdowns = []

        for group in dd_groups.unique():
            mask = dd_groups == group
            if not is_dd[mask].any():
                continue

            dd_data = drawdown[mask]

            start_date = dd_data.index[0]
            end_date = dd_data.index[-1]
            depth = abs(dd_data.min())

            # Find recovery (next new high after end)
            recovery_date = None
            post_dd = cumulative_max.loc[end_date:]
            if len(post_dd) > 1:
                new_highs = post_dd > post_dd.iloc[0]
                if new_highs.any():
                    recovery_date = new_highs.idxmax()

            # Calculate durations
            duration_days = (end_date - start_date).days if hasattr(start_date, 'days') else len(dd_data)
            recovery_days = (
                (recovery_date - end_date).days
                if recovery_date and hasattr(recovery_date, 'days')
                else None
            )

            drawdowns.append(DrawdownInfo(
                start_date=start_date,
                end_date=end_date,
                recovery_date=recovery_date,
                depth=depth,
                duration_days=duration_days,
                recovery_days=recovery_days,
            ))

        # Sort by depth
        drawdowns.sort(key=lambda x: x.depth, reverse=True)
        return drawdowns

    @staticmethod
    def value_at_risk(
        returns: pd.Series,
        confidence_level: float = 0.95,
        method: str = 'historical'
    ) -> float:
        """
        Calculate Value at Risk.

        Args:
            returns: Series of returns
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            method: 'historical' or 'parametric'

        Returns:
            VaR as positive number (expected loss at confidence level)
        """
        if len(returns) == 0:
            return 0.0

        if method == 'historical':
            # Historical VaR
            var = abs(returns.quantile(1 - confidence_level))
        else:
            # Parametric (normal distribution)
            from scipy import stats
            z_score = stats.norm.ppf(1 - confidence_level)
            var = abs(returns.mean() + z_score * returns.std())

        return var

    @staticmethod
    def conditional_var(
        returns: pd.Series,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate Conditional VaR (Expected Shortfall).

        The expected loss given that loss exceeds VaR.

        Args:
            returns: Series of returns
            confidence_level: Confidence level

        Returns:
            CVaR as positive number
        """
        if len(returns) == 0:
            return 0.0

        var = returns.quantile(1 - confidence_level)
        cvar = abs(returns[returns <= var].mean())

        return cvar if not np.isnan(cvar) else 0.0

    @staticmethod
    def calmar_ratio(
        returns: pd.Series,
        equity_curve: pd.Series,
        trading_days: int = DEFAULT_TRADING_DAYS
    ) -> float:
        """
        Calculate Calmar ratio.

        Calmar = Annualized Return / Max Drawdown

        Args:
            returns: Series of returns
            equity_curve: Time series of portfolio values
            trading_days: Trading days per year

        Returns:
            Calmar ratio
        """
        annual_return = RiskMetrics.annualized_return(returns, trading_days)
        max_dd, _ = RiskMetrics.max_drawdown(equity_curve)

        if max_dd == 0:
            return 0.0

        return annual_return / max_dd

    @staticmethod
    def omega_ratio(
        returns: pd.Series,
        threshold: float = 0.0
    ) -> float:
        """
        Calculate Omega ratio.

        Ratio of probability-weighted gains to losses.

        Args:
            returns: Series of returns
            threshold: Minimum acceptable return

        Returns:
            Omega ratio
        """
        if len(returns) == 0:
            return 0.0

        excess = returns - threshold
        gains = excess[excess > 0].sum()
        losses = abs(excess[excess < 0].sum())

        if losses == 0:
            return np.inf if gains > 0 else 0.0

        return gains / losses

    @staticmethod
    def information_ratio(
        returns: pd.Series,
        benchmark_returns: pd.Series,
        trading_days: int = DEFAULT_TRADING_DAYS
    ) -> float:
        """
        Calculate Information Ratio.

        IR = Active Return / Tracking Error

        Args:
            returns: Portfolio returns
            benchmark_returns: Benchmark returns
            trading_days: Trading days per year

        Returns:
            Information ratio
        """
        # Align series
        common_idx = returns.index.intersection(benchmark_returns.index)
        if len(common_idx) == 0:
            return 0.0

        active_returns = returns.loc[common_idx] - benchmark_returns.loc[common_idx]
        tracking_error = active_returns.std() * np.sqrt(trading_days)

        if tracking_error == 0:
            return 0.0

        return active_returns.mean() * trading_days / tracking_error

    @staticmethod
    def calculate_all_metrics(
        equity_curve: pd.Series,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        trading_days: int = DEFAULT_TRADING_DAYS,
    ) -> dict:
        """
        Calculate all risk metrics at once.

        Args:
            equity_curve: Time series of portfolio values
            risk_free_rate: Annual risk-free rate
            trading_days: Trading days per year

        Returns:
            Dictionary of all metrics
        """
        returns = RiskMetrics.calculate_returns(equity_curve)
        max_dd, max_dd_duration = RiskMetrics.max_drawdown(equity_curve)

        return {
            'annualized_return': RiskMetrics.annualized_return(returns, trading_days),
            'annualized_volatility': RiskMetrics.annualized_volatility(returns, trading_days),
            'sharpe_ratio': RiskMetrics.sharpe_ratio(returns, risk_free_rate, trading_days),
            'sortino_ratio': RiskMetrics.sortino_ratio(returns, risk_free_rate, trading_days),
            'max_drawdown': max_dd,
            'max_drawdown_duration': max_dd_duration,
            'calmar_ratio': RiskMetrics.calmar_ratio(returns, equity_curve, trading_days),
            'var_95': RiskMetrics.value_at_risk(returns, 0.95),
            'cvar_95': RiskMetrics.conditional_var(returns, 0.95),
            'var_99': RiskMetrics.value_at_risk(returns, 0.99),
            'cvar_99': RiskMetrics.conditional_var(returns, 0.99),
            'omega_ratio': RiskMetrics.omega_ratio(returns),
            'skewness': returns.skew() if len(returns) > 0 else 0.0,
            'kurtosis': returns.kurtosis() if len(returns) > 0 else 0.0,
            'positive_days_pct': (returns > 0).mean() if len(returns) > 0 else 0.0,
            'best_day': returns.max() if len(returns) > 0 else 0.0,
            'worst_day': returns.min() if len(returns) > 0 else 0.0,
        }
