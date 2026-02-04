"""
Generate sample CSV data for testing the backtesting framework.

Creates realistic-looking OHLCV data for multiple symbols.
"""

import sys
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.synthetic import SyntheticDataGenerator


def main():
    """Generate sample data files."""
    output_dir = Path(__file__).parent.parent / 'data' / 'sample'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating sample market data...")
    print(f"Output directory: {output_dir}")

    # Define symbols with their characteristics
    symbols_config = {
        'AAPL': {'price': 150.0, 'drift': 0.12, 'vol': 0.25},
        'GOOGL': {'price': 2800.0, 'drift': 0.10, 'vol': 0.28},
        'MSFT': {'price': 380.0, 'drift': 0.15, 'vol': 0.22},
        'AMZN': {'price': 170.0, 'drift': 0.08, 'vol': 0.30},
        'TSLA': {'price': 250.0, 'drift': 0.05, 'vol': 0.50},
        'SPY': {'price': 450.0, 'drift': 0.10, 'vol': 0.15},
    }

    start_date = datetime(2018, 1, 1)
    end_date = datetime(2023, 12, 31)

    for symbol, config in symbols_config.items():
        print(f"\nGenerating {symbol}...")

        generator = SyntheticDataGenerator(
            symbols=[symbol],
            start_date=start_date,
            end_date=end_date,
            bar_type='1D',
            initial_prices={symbol: config['price']},
            annual_drift=config['drift'],
            annual_volatility=config['vol'],
            seed=hash(symbol) % (2**31),
        )

        # Load data
        generator.load_data()

        # Save to CSV
        generator.save_to_csv(str(output_dir))

    print("\n" + "=" * 50)
    print("Sample data generation complete!")
    print(f"Files saved to: {output_dir}")
    print("\nGenerated files:")
    for f in output_dir.glob('*.csv'):
        print(f"  - {f.name}")


if __name__ == '__main__':
    main()
