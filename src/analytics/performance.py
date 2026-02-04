"""
Performance Analytics for comprehensive backtest analysis.

Provides detailed analysis of:
- Portfolio performance metrics
- Trade-level analysis
- Risk metrics
- Period-based analysis
- Drawdown analysis
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.events import FillEvent
from src.portfolio.portfolio import Portfolio
from src.risk.metrics import RiskMetrics


@dataclass
class TradeRecord:
    """Record of a completed round-trip trade."""
    symbol: str
    side: str  # 'LONG' or 'SHORT'
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: int
    gross_pnl: float
    commission: float
    net_pnl: float
    return_pct: float
    holding_period_days: float
    mae: float  # Maximum Adverse Excursion
    mfe: float  # Maximum Favorable Excursion


class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for backtests.

    Analyzes portfolio performance, individual trades, and risk metrics.
    """

    def __init__(self, portfolio: Portfolio) -> None:
        """
        Initialize performance analyzer.

        Args:
            portfolio: Portfolio to analyze
        """
        self.portfolio = portfolio

    def generate_report(self) -> Dict[str, Any]:
        """
        Generate complete performance report.

        Returns:
            Dictionary containing all performance metrics
        """
        # Extract equity curve
        equity_curve = self._get_equity_curve()
        returns = RiskMetrics.calculate_returns(equity_curve)

        report = {
            'summary': self._calculate_summary_stats(equity_curve, returns),
            'risk_metrics': self._calculate_risk_metrics(equity_curve, returns),
            'trade_analysis': self._analyze_trades(),
            'period_analysis': self._analyze_by_period(returns),
            'drawdown_analysis': self._analyze_drawdowns(equity_curve),
            'monthly_returns': self._calculate_monthly_returns(returns),
        }

        return report

    def _get_equity_curve(self) -> pd.Series:
        """Extract equity curve as pandas Series."""
        if not self.portfolio.equity_curve:
            return pd.Series(dtype=float)

        timestamps = [ep.timestamp for ep in self.portfolio.equity_curve]
        values = [float(ep.total_value) for ep in self.portfolio.equity_curve]

        return pd.Series(data=values, index=timestamps)

    def _calculate_summary_stats(
        self,
        equity_curve: pd.Series,
        returns: pd.Series
    ) -> Dict[str, Any]:
        """Calculate summary statistics."""
        if len(equity_curve) == 0:
            return {}

        initial_capital = float(self.portfolio.initial_capital)
        final_value = float(equity_curve.iloc[-1])
        total_return = (final_value - initial_capital) / initial_capital

        # Calculate duration
        start_date = equity_curve.index[0]
        end_date = equity_curve.index[-1]

        if hasattr(start_date, 'days'):
            days = (end_date - start_date).days
        else:
            days = len(equity_curve)

        years = days / 365.25
        cagr = (final_value / initial_capital) ** (1 / years) - 1 if years > 0 else 0

        # Count trades
        total_trades = len(self.portfolio.all_fills)

        return {
            'initial_capital': initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'cagr': cagr,
            'cagr_pct': cagr * 100,
            'total_trades': total_trades,
            'total_fills': total_trades,
            'start_date': str(start_date),
            'end_date': str(end_date),
            'duration_days': days,
            'duration_years': years,
        }

    def _calculate_risk_metrics(
        self,
        equity_curve: pd.Series,
        returns: pd.Series
    ) -> Dict[str, Any]:
        """Calculate risk-adjusted metrics."""
        if len(returns) == 0:
            return {}

        return RiskMetrics.calculate_all_metrics(equity_curve)

    def _analyze_trades(self) -> Dict[str, Any]:
        """Analyze individual trades."""
        trades = self._identify_round_trips()

        if not trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0.0,
            }

        winning_trades = [t for t in trades if t.net_pnl > 0]
        losing_trades = [t for t in trades if t.net_pnl < 0]
        breakeven_trades = [t for t in trades if t.net_pnl == 0]

        # Calculate statistics
        avg_win = np.mean([t.net_pnl for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.net_pnl for t in losing_trades]) if losing_trades else 0
        largest_win = max([t.net_pnl for t in winning_trades]) if winning_trades else 0
        largest_loss = min([t.net_pnl for t in losing_trades]) if losing_trades else 0

        # Profit factor
        gross_profit = sum(t.net_pnl for t in winning_trades)
        gross_loss = abs(sum(t.net_pnl for t in losing_trades))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Average holding period
        avg_holding = np.mean([t.holding_period_days for t in trades])

        # Expectancy
        win_rate = len(winning_trades) / len(trades) if trades else 0
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * abs(avg_loss))

        return {
            'total_trades': len(trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'breakeven_trades': len(breakeven_trades),
            'win_rate': win_rate,
            'win_rate_pct': win_rate * 100,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'avg_trade': np.mean([t.net_pnl for t in trades]),
            'largest_win': largest_win,
            'largest_loss': largest_loss,
            'profit_factor': profit_factor,
            'avg_holding_period_days': avg_holding,
            'expectancy': expectancy,
            'total_commission': sum(t.commission for t in trades),
            'avg_win_return_pct': np.mean([t.return_pct for t in winning_trades]) * 100 if winning_trades else 0,
            'avg_loss_return_pct': np.mean([t.return_pct for t in losing_trades]) * 100 if losing_trades else 0,
        }

    def _identify_round_trips(self) -> List[TradeRecord]:
        """Identify completed round-trip trades from fills."""
        fills = self.portfolio.all_fills

        # Group fills by symbol
        by_symbol = defaultdict(list)
        for fill in fills:
            by_symbol[fill.symbol].append(fill)

        trades = []

        for symbol, symbol_fills in by_symbol.items():
            # Sort by timestamp
            symbol_fills.sort(key=lambda x: x.timestamp)

            # Track position and entries
            position_qty = 0
            entry_fills: List[FillEvent] = []

            for fill in symbol_fills:
                if fill.side == 'BUY':
                    qty_change = fill.quantity
                else:
                    qty_change = -fill.quantity

                old_qty = position_qty
                new_qty = position_qty + qty_change

                # Check for closing trade
                if old_qty != 0 and (new_qty * old_qty <= 0 or abs(new_qty) < abs(old_qty)):
                    # Position is being reduced or closed
                    close_qty = min(abs(qty_change), abs(old_qty))

                    # Calculate trade record
                    trade = self._create_trade_record(
                        symbol=symbol,
                        entry_fills=entry_fills,
                        exit_fill=fill,
                        close_qty=close_qty,
                        was_long=old_qty > 0,
                    )
                    trades.append(trade)

                    # Update entries
                    remaining_to_close = close_qty
                    new_entry_fills = []

                    for ef in entry_fills:
                        if remaining_to_close >= ef.quantity:
                            remaining_to_close -= ef.quantity
                        elif remaining_to_close > 0:
                            # Partial close
                            new_entry_fills.append(ef)  # Keep remainder
                            remaining_to_close = 0
                        else:
                            new_entry_fills.append(ef)

                    entry_fills = new_entry_fills

                # Check for opening trade
                if (old_qty == 0 and new_qty != 0) or (old_qty * qty_change > 0):
                    # Opening or adding to position
                    entry_fills.append(fill)

                position_qty = new_qty

        return trades

    def _create_trade_record(
        self,
        symbol: str,
        entry_fills: List[FillEvent],
        exit_fill: FillEvent,
        close_qty: int,
        was_long: bool,
    ) -> TradeRecord:
        """Create a trade record from entry and exit fills."""
        # Calculate average entry price
        total_entry_value = sum(float(f.fill_price) * f.quantity for f in entry_fills)
        total_entry_qty = sum(f.quantity for f in entry_fills)
        avg_entry_price = total_entry_value / total_entry_qty if total_entry_qty > 0 else 0

        exit_price = float(exit_fill.fill_price)

        # Calculate PnL
        if was_long:
            gross_pnl = close_qty * (exit_price - avg_entry_price)
        else:
            gross_pnl = close_qty * (avg_entry_price - exit_price)

        # Commission
        entry_commission = sum(float(f.commission) for f in entry_fills)
        exit_commission = float(exit_fill.commission)
        total_commission = entry_commission + exit_commission

        net_pnl = gross_pnl - total_commission

        # Return percentage
        cost_basis = close_qty * avg_entry_price
        return_pct = net_pnl / cost_basis if cost_basis > 0 else 0

        # Holding period
        entry_time = entry_fills[0].timestamp if entry_fills else exit_fill.timestamp
        exit_time = exit_fill.timestamp

        if hasattr(entry_time, 'days'):
            holding_days = (exit_time - entry_time).total_seconds() / 86400
        else:
            holding_days = 1  # Default

        return TradeRecord(
            symbol=symbol,
            side='LONG' if was_long else 'SHORT',
            entry_time=entry_time,
            exit_time=exit_time,
            entry_price=avg_entry_price,
            exit_price=exit_price,
            quantity=close_qty,
            gross_pnl=gross_pnl,
            commission=total_commission,
            net_pnl=net_pnl,
            return_pct=return_pct,
            holding_period_days=holding_days,
            mae=0.0,  # Would need intraday data
            mfe=0.0,
        )

    def _analyze_by_period(self, returns: pd.Series) -> Dict[str, Any]:
        """Analyze returns by time period."""
        if len(returns) == 0:
            return {}

        # Ensure datetime index
        if not isinstance(returns.index, pd.DatetimeIndex):
            return {}

        # Monthly
        monthly = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)

        # Yearly
        yearly = returns.resample('Y').apply(lambda x: (1 + x).prod() - 1)

        return {
            'monthly_returns': {
                'mean': monthly.mean(),
                'std': monthly.std(),
                'best': monthly.max(),
                'worst': monthly.min(),
                'positive_months': (monthly > 0).sum(),
                'negative_months': (monthly < 0).sum(),
            },
            'yearly_returns': {
                'mean': yearly.mean(),
                'std': yearly.std(),
                'best': yearly.max(),
                'worst': yearly.min(),
                'positive_years': (yearly > 0).sum(),
                'negative_years': (yearly < 0).sum(),
            },
        }

    def _analyze_drawdowns(self, equity_curve: pd.Series) -> Dict[str, Any]:
        """Analyze drawdowns in detail."""
        drawdowns = RiskMetrics.drawdown_analysis(equity_curve)

        if not drawdowns:
            return {
                'num_drawdowns': 0,
                'avg_drawdown': 0.0,
                'avg_duration': 0,
            }

        return {
            'num_drawdowns': len(drawdowns),
            'avg_drawdown': np.mean([dd.depth for dd in drawdowns]),
            'avg_duration': np.mean([dd.duration_days for dd in drawdowns]),
            'max_drawdown': drawdowns[0].depth if drawdowns else 0,
            'max_drawdown_duration': drawdowns[0].duration_days if drawdowns else 0,
            'top_5_drawdowns': [
                {
                    'depth': dd.depth,
                    'start': str(dd.start_date),
                    'end': str(dd.end_date),
                    'duration': dd.duration_days,
                }
                for dd in drawdowns[:5]
            ],
        }

    def _calculate_monthly_returns(self, returns: pd.Series) -> Dict[str, Dict[str, float]]:
        """Calculate monthly returns matrix."""
        if len(returns) == 0 or not isinstance(returns.index, pd.DatetimeIndex):
            return {}

        # Resample to monthly
        monthly = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)

        # Create year-month matrix
        result = {}
        for date, ret in monthly.items():
            year = str(date.year)
            month = date.strftime('%b')

            if year not in result:
                result[year] = {}
            result[year][month] = ret

        return result

    def print_report(self) -> None:
        """Print formatted performance report."""
        report = self.generate_report()

        print("\n" + "="*60)
        print("PERFORMANCE REPORT")
        print("="*60)

        # Summary
        if 'summary' in report:
            print("\n--- SUMMARY ---")
            s = report['summary']
            print(f"Initial Capital:    ${s.get('initial_capital', 0):,.2f}")
            print(f"Final Value:        ${s.get('final_value', 0):,.2f}")
            print(f"Total Return:       {s.get('total_return_pct', 0):.2f}%")
            print(f"CAGR:               {s.get('cagr_pct', 0):.2f}%")
            print(f"Duration:           {s.get('duration_days', 0)} days")

        # Risk Metrics
        if 'risk_metrics' in report:
            print("\n--- RISK METRICS ---")
            r = report['risk_metrics']
            print(f"Sharpe Ratio:       {r.get('sharpe_ratio', 0):.2f}")
            print(f"Sortino Ratio:      {r.get('sortino_ratio', 0):.2f}")
            print(f"Calmar Ratio:       {r.get('calmar_ratio', 0):.2f}")
            print(f"Max Drawdown:       {r.get('max_drawdown', 0)*100:.2f}%")
            print(f"Volatility (Ann):   {r.get('annualized_volatility', 0)*100:.2f}%")
            print(f"VaR 95%:            {r.get('var_95', 0)*100:.2f}%")

        # Trade Analysis
        if 'trade_analysis' in report:
            print("\n--- TRADE ANALYSIS ---")
            t = report['trade_analysis']
            print(f"Total Trades:       {t.get('total_trades', 0)}")
            print(f"Win Rate:           {t.get('win_rate_pct', 0):.1f}%")
            print(f"Profit Factor:      {t.get('profit_factor', 0):.2f}")
            print(f"Avg Win:            ${t.get('avg_win', 0):,.2f}")
            print(f"Avg Loss:           ${t.get('avg_loss', 0):,.2f}")
            print(f"Expectancy:         ${t.get('expectancy', 0):,.2f}")

        print("\n" + "="*60)
