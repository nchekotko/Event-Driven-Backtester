"""
Simple Backtest Example.

Demonstrates basic usage of the event-driven backtesting framework
with a momentum strategy on synthetic data.
"""

import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.backtester import Backtester, BacktestConfig
from src.data.synthetic import SyntheticDataGenerator
from src.strategies.momentum import MomentumStrategy
from src.strategies.position_sizing import PercentagePortfolioSizer
from src.execution.commission import PerShareCommission
from src.execution.slippage import FixedSlippageModel
from src.risk.manager import RiskManager


def main():
    """Run a simple backtest with momentum strategy."""
    print("=" * 60)
    print("Event-Driven Backtesting Framework - Demo")
    print("=" * 60)

    # Configuration
    symbols = ['AAPL', 'GOOGL', 'MSFT']
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2023, 12, 31)
    initial_capital = Decimal('100000')

    # Create synthetic data generator
    print("\nGenerating synthetic market data...")
    data_handler = SyntheticDataGenerator(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        bar_type='1D',
        initial_prices={'AAPL': 300.0, 'GOOGL': 1500.0, 'MSFT': 200.0},
        annual_drift=0.08,  # 8% annual drift
        annual_volatility=0.25,  # 25% annual volatility
        seed=42,  # For reproducibility
    )

    # Create momentum strategy
    print("Initializing momentum strategy...")
    strategy = MomentumStrategy(
        lookback=20,  # 20-day momentum
        threshold=0.01,  # 1% threshold
        use_log_returns=True,
        exit_on_opposite=True,
    )

    # Position sizer - 5% of portfolio per position
    position_sizer = PercentagePortfolioSizer(
        percentage=0.05,
        max_percentage=0.15,
    )
    strategy.position_sizer = position_sizer

    # Execution costs
    commission_model = PerShareCommission(
        cost_per_share=Decimal('0.005'),
        min_commission=Decimal('1.00'),
    )

    slippage_model = FixedSlippageModel(slippage_bps=5.0)

    # Risk manager
    risk_manager = RiskManager(
        max_position_size=0.15,  # 15% max per position
        max_portfolio_leverage=1.0,  # No leverage
        daily_loss_limit=0.03,  # 3% daily loss limit
    )

    # Create backtest config
    config = BacktestConfig(
        initial_capital=initial_capital,
        commission_model=commission_model,
        slippage_model=slippage_model,
        position_sizer=position_sizer,
        risk_manager=risk_manager,
        log_frequency=500,
    )

    # Create and run backtester
    print("\nInitializing backtester...")
    backtester = Backtester(
        initial_capital=initial_capital,
        data_handler=data_handler,
        strategy=strategy,
        risk_manager=risk_manager,
        config=config,
    )

    # Run backtest
    print("\nRunning backtest...")
    print("-" * 60)

    analyzer = backtester.run(
        start_date=start_date,
        end_date=end_date,
        show_progress=True,
    )

    # Print performance report
    print("\n")
    analyzer.print_report()

    # Get detailed report
    report = analyzer.generate_report()

    # Print additional insights
    print("\n--- ADDITIONAL INSIGHTS ---")

    if 'trade_analysis' in report:
        t = report['trade_analysis']
        print(f"\nTotal Commission Paid: ${t.get('total_commission', 0):,.2f}")

    if 'period_analysis' in report and 'monthly_returns' in report['period_analysis']:
        m = report['period_analysis']['monthly_returns']
        print(f"\nBest Month:  {m.get('best', 0)*100:+.1f}%")
        print(f"Worst Month: {m.get('worst', 0)*100:+.1f}%")
        print(f"Positive Months: {m.get('positive_months', 0)}")
        print(f"Negative Months: {m.get('negative_months', 0)}")

    return analyzer


if __name__ == '__main__':
    analyzer = main()
