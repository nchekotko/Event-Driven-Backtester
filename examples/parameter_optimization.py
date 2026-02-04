"""
Parameter Optimization Example.

Demonstrates how to run multiple backtests with different parameters
to find optimal strategy settings.
"""

import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.backtester import Backtester, BacktestConfig
from src.data.synthetic import SyntheticDataGenerator
from src.strategies.momentum import MomentumStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.position_sizing import PercentagePortfolioSizer
from src.execution.commission import PerShareCommission
from src.execution.slippage import FixedSlippageModel


def run_parameter_sweep(
    strategy_class,
    parameter_grid: Dict[str, List[Any]],
    data_handler_kwargs: Dict[str, Any],
    initial_capital: Decimal = Decimal('100000'),
) -> List[Dict]:
    """
    Run backtests across a grid of parameters.

    Args:
        strategy_class: Strategy class to instantiate
        parameter_grid: Dictionary of parameter names to values
        data_handler_kwargs: Arguments for data handler
        initial_capital: Starting capital

    Returns:
        List of results for each parameter combination
    """
    import itertools

    # Generate all combinations
    param_names = list(parameter_grid.keys())
    param_values = list(parameter_grid.values())
    combinations = list(itertools.product(*param_values))

    results = []
    total_runs = len(combinations)

    print(f"Running {total_runs} parameter combinations...")
    print("-" * 60)

    for i, combo in enumerate(combinations, 1):
        params = dict(zip(param_names, combo))

        # Create fresh data handler for each run
        data_handler = SyntheticDataGenerator(**data_handler_kwargs)

        # Create strategy with parameters
        strategy = strategy_class(**params)
        strategy.position_sizer = PercentagePortfolioSizer(percentage=0.05)

        # Create backtest config
        config = BacktestConfig(
            initial_capital=initial_capital,
            commission_model=PerShareCommission(Decimal('0.005')),
            slippage_model=FixedSlippageModel(5.0),
            log_frequency=10000,  # Less verbose
        )

        # Run backtest
        backtester = Backtester(
            initial_capital=initial_capital,
            data_handler=data_handler,
            strategy=strategy,
            config=config,
        )

        analyzer = backtester.run(show_progress=False)
        report = analyzer.generate_report()

        # Extract key metrics
        summary = report.get('summary', {})
        risk = report.get('risk_metrics', {})
        trades = report.get('trade_analysis', {})

        result = {
            'parameters': params,
            'total_return': summary.get('total_return_pct', 0),
            'cagr': summary.get('cagr_pct', 0),
            'sharpe_ratio': risk.get('sharpe_ratio', 0),
            'sortino_ratio': risk.get('sortino_ratio', 0),
            'max_drawdown': risk.get('max_drawdown', 0) * 100,
            'win_rate': trades.get('win_rate_pct', 0),
            'profit_factor': trades.get('profit_factor', 0),
            'total_trades': trades.get('total_trades', 0),
        }

        results.append(result)

        # Progress update
        print(f"[{i}/{total_runs}] {params} -> Sharpe: {result['sharpe_ratio']:.2f}, Return: {result['total_return']:.1f}%")

    return results


def analyze_results(results: List[Dict]) -> None:
    """Analyze and display optimization results."""
    import pandas as pd

    # Convert to DataFrame
    df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)

    # Sort by Sharpe ratio
    df_sorted = df.sort_values('sharpe_ratio', ascending=False)

    print("\n--- TOP 5 BY SHARPE RATIO ---")
    for i, row in df_sorted.head(5).iterrows():
        print(f"\n{row['parameters']}")
        print(f"  Sharpe: {row['sharpe_ratio']:.3f}")
        print(f"  Return: {row['total_return']:.1f}%")
        print(f"  Max DD: {row['max_drawdown']:.1f}%")
        print(f"  Trades: {row['total_trades']}")

    # Sort by total return
    df_sorted = df.sort_values('total_return', ascending=False)

    print("\n--- TOP 5 BY TOTAL RETURN ---")
    for i, row in df_sorted.head(5).iterrows():
        print(f"\n{row['parameters']}")
        print(f"  Return: {row['total_return']:.1f}%")
        print(f"  Sharpe: {row['sharpe_ratio']:.3f}")
        print(f"  Max DD: {row['max_drawdown']:.1f}%")

    # Summary statistics
    print("\n--- SUMMARY STATISTICS ---")
    print(f"Average Sharpe: {df['sharpe_ratio'].mean():.3f}")
    print(f"Best Sharpe: {df['sharpe_ratio'].max():.3f}")
    print(f"Average Return: {df['total_return'].mean():.1f}%")
    print(f"Best Return: {df['total_return'].max():.1f}%")


def main():
    """Run parameter optimization demo."""
    print("=" * 60)
    print("Parameter Optimization Demo")
    print("=" * 60)

    # Data handler configuration
    data_kwargs = {
        'symbols': ['SPY'],
        'start_date': datetime(2018, 1, 1),
        'end_date': datetime(2023, 12, 31),
        'bar_type': '1D',
        'initial_prices': {'SPY': 270.0},
        'annual_drift': 0.10,
        'annual_volatility': 0.18,
        'seed': 42,
    }

    # Parameter grid for momentum strategy
    print("\n### MOMENTUM STRATEGY OPTIMIZATION ###\n")

    momentum_grid = {
        'lookback': [10, 20, 30, 50],
        'threshold': [0.005, 0.01, 0.02, 0.03],
    }

    momentum_results = run_parameter_sweep(
        strategy_class=MomentumStrategy,
        parameter_grid=momentum_grid,
        data_handler_kwargs=data_kwargs,
    )

    analyze_results(momentum_results)

    # Parameter grid for mean reversion strategy
    print("\n\n### MEAN REVERSION STRATEGY OPTIMIZATION ###\n")

    # Use mean-reverting data for this test
    mean_rev_data_kwargs = data_kwargs.copy()
    mean_rev_data_kwargs['seed'] = 123

    mean_rev_grid = {
        'lookback': [10, 20, 30],
        'num_std': [1.5, 2.0, 2.5],
    }

    mean_rev_results = run_parameter_sweep(
        strategy_class=MeanReversionStrategy,
        parameter_grid=mean_rev_grid,
        data_handler_kwargs=mean_rev_data_kwargs,
    )

    analyze_results(mean_rev_results)


if __name__ == '__main__':
    main()
