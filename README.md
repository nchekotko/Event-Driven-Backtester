# Event-Driven Backtesting Framework

A production-grade, event-driven backtesting framework for quantitative trading strategies. Built with Python and optional native extensions (Rust/C++), featuring realistic execution simulation, comprehensive risk management, and detailed performance analytics.

## Features

- **Event-Driven Architecture**: Clean separation between market data, strategy logic, and execution
- **High-Performance Native Extensions**:
  - Optional Rust accelerators for technical indicators (15-30x faster)
  - C++ orderbook simulation for realistic execution
  - Automatic fallback to NumPy implementations
- **Technical Indicators**:
  - SMA, EMA, RSI, MACD, ATR, Bollinger Bands
  - All indicators support Rust acceleration
  - Drop-in replacement for NumPy calculations
- **Realistic Execution Simulation**:
  - Multiple order types (Market, Limit, Stop, Stop-Limit)
  - Configurable slippage models (Fixed, Volume-based, Almgren-Chriss)
  - Commission models (Per-share, Percentage, Tiered, IB-style)
  - Partial fill simulation
  - Orderbook-based execution (with C++ backend)
- **Risk Management**:
  - Pre-trade risk checks
  - Position size limits
  - Portfolio leverage limits
  - Daily loss limits
  - Correlation risk monitoring
- **Performance Analytics**:
  - Comprehensive performance metrics (Sharpe, Sortino, Calmar, etc.)
  - Detailed trade analysis
  - Drawdown analysis
  - Monthly returns breakdown
- **Built-in Strategies**:
  - Momentum Strategy
  - Mean Reversion (Bollinger Bands)
  - RSI Mean Reversion
  - Statistical Arbitrage (Pairs Trading)
- **Position Sizing**:
  - Fixed quantity
  - Percentage of portfolio
  - Volatility targeting
  - Kelly criterion
  - ATR-based

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/event-driven-backtester.git
cd event-driven-backtester

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies (Python only)
pip install -e ".[dev]"

# Install with native extensions (optional, for maximum performance)
pip install -e ".[all]"
python scripts/build_native.py
```

### Native Extensions (Optional)

For maximum performance, build the native Rust and C++ extensions:

```bash
# Prerequisites
# - Rust toolchain (https://rustup.rs/)
# - CMake and C++ compiler

# Build all native extensions
python scripts/build_native.py

# Or build individually
cd native/rust && maturin develop --release
cd native/cpp && mkdir build && cd build && cmake .. && make
```

The framework automatically detects and uses native extensions when available, with seamless fallback to NumPy implementations.

## Quick Start

```python
from datetime import datetime
from decimal import Decimal

from src.core.backtester import Backtester
from src.data.synthetic import SyntheticDataGenerator
from src.strategies.momentum import MomentumStrategy
from src.strategies.position_sizing import PercentagePortfolioSizer

# Create data handler with synthetic data
data_handler = SyntheticDataGenerator(
    symbols=['AAPL', 'GOOGL'],
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2023, 12, 31),
    seed=42,
)

# Create strategy
strategy = MomentumStrategy(lookback=20, threshold=0.01)
strategy.position_sizer = PercentagePortfolioSizer(percentage=0.05)

# Run backtest
backtester = Backtester(
    initial_capital=Decimal('100000'),
    data_handler=data_handler,
    strategy=strategy,
)

analyzer = backtester.run()
analyzer.print_report()
```

## Project Structure

```
event-driven-backtester/
├── src/
│   ├── core/                  # Core components
│   │   ├── events.py          # Event type definitions
│   │   ├── event_queue.py     # Priority queue implementation
│   │   └── backtester.py      # Main backtesting engine
│   ├── data/                  # Data handling
│   │   ├── base.py            # DataHandler interface
│   │   ├── csv_handler.py     # CSV file loader
│   │   └── synthetic.py       # Synthetic data generator
│   ├── strategies/            # Trading strategies
│   │   ├── base.py            # Strategy interface
│   │   ├── momentum.py        # Momentum strategies
│   │   ├── mean_reversion.py  # Mean reversion strategies
│   │   ├── indicators.py      # Technical indicators (Rust-accelerated)
│   │   └── position_sizing.py # Position sizing algorithms
│   ├── execution/             # Order execution
│   │   ├── handler.py         # Execution handler
│   │   ├── commission.py      # Commission models
│   │   ├── slippage.py        # Slippage models
│   │   └── orderbook_handler.py # Orderbook-based execution
│   ├── portfolio/             # Portfolio management
│   │   └── portfolio.py       # Portfolio state management
│   ├── risk/                  # Risk management
│   │   ├── manager.py         # Pre-trade risk checks
│   │   └── metrics.py         # Risk metric calculations
│   └── analytics/             # Performance analysis
│       ├── performance.py     # Performance analyzer
│       └── reporting.py       # Report generation
├── native/                    # Native extensions
│   ├── rust/                  # Rust indicators (PyO3/Maturin)
│   │   ├── Cargo.toml
│   │   └── src/               # Rust source code
│   └── cpp/                   # C++ orderbook (pybind11)
│       ├── CMakeLists.txt
│       ├── include/           # C++ headers
│       └── src/               # C++ source code
├── scripts/
│   ├── build_native.py        # Build native extensions
│   └── generate_sample_data.py
├── tests/                     # Test suite
├── examples/                  # Usage examples
│   ├── simple_backtest.py
│   └── parameter_optimization.py
├── data/                      # Data directory
├── configs/                   # Configuration files
└── pyproject.toml             # Project configuration
```

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Examples

### Simple Backtest
```bash
python examples/simple_backtest.py
```

### Parameter Optimization
```bash
python examples/parameter_optimization.py
```

### Generate Sample Data
```bash
python scripts/generate_sample_data.py
```

## Creating Custom Strategies

```python
from src.strategies.base import Strategy
from src.core.events import BarEvent, MarketEvent

class MyStrategy(Strategy):
    def __init__(self, param1=10, **kwargs):
        super().__init__(**kwargs)
        self.param1 = param1

    def calculate_signals(self, event: MarketEvent) -> None:
        if not isinstance(event, BarEvent):
            return

        # Get historical data
        bars = self.data.get_latest_bars(event.symbol, self.param1)

        # Your logic here
        # ...

        # Generate signal
        if should_go_long:
            self.generate_signal(
                symbol=event.symbol,
                signal_type='LONG',
                timestamp=event.timestamp,
                strength=0.8,
            )
```

## Technical Indicators

The framework includes high-performance technical indicators with optional Rust acceleration:

```python
from src.strategies.indicators import sma, ema, rsi, macd, atr, bollinger_bands
import numpy as np

prices = np.array([100.0, 101.0, 102.0, 101.5, 103.0, ...])

# Simple Moving Average
sma_values = sma(prices, period=20)

# Exponential Moving Average
ema_values = ema(prices, period=12)

# Relative Strength Index
rsi_values = rsi(prices, period=14)

# MACD
macd_line, signal_line, histogram = macd(prices, fast_period=12, slow_period=26, signal_period=9)

# Bollinger Bands
upper, middle, lower = bollinger_bands(prices, period=20, num_std=2.0)

# Average True Range
atr_values = atr(high, low, close, period=14)

# Check which backend is being used
from src.strategies.indicators import get_backend, is_native_available
print(f"Backend: {get_backend()}")  # 'rust' or 'numpy'
print(f"Native available: {is_native_available()}")
```

## Configuration Options

### Backtest Configuration
```python
from src.core.backtester import BacktestConfig

config = BacktestConfig(
    initial_capital=Decimal('100000'),
    commission_model=PerShareCommission(cost_per_share=Decimal('0.005')),
    slippage_model=FixedSlippageModel(slippage_bps=5.0),
    risk_manager=RiskManager(
        max_position_size=0.10,
        max_portfolio_leverage=1.0,
        daily_loss_limit=0.03,
    ),
)
```

## Performance Metrics

The framework calculates the following metrics:

- **Return Metrics**: Total Return, CAGR, Annualized Return
- **Risk Metrics**: Volatility, Max Drawdown, VaR, CVaR
- **Risk-Adjusted**: Sharpe Ratio, Sortino Ratio, Calmar Ratio
- **Trade Metrics**: Win Rate, Profit Factor, Expectancy
- **Period Analysis**: Monthly/Yearly returns breakdown

## Performance

With Rust extensions enabled, typical performance improvements:

| Indicator | NumPy | Rust | Speedup |
|-----------|-------|------|---------|
| SMA       | 1.0x  | 18x  | 18x     |
| EMA       | 1.0x  | 22x  | 22x     |
| RSI       | 1.0x  | 25x  | 25x     |
| MACD      | 1.0x  | 20x  | 20x     |
| Bollinger | 1.0x  | 15x  | 15x     |

Benchmarked on 100,000 data points, Intel i7-12700K.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Disclaimer

This software is for educational and research purposes only. It is not financial advice. Always do your own research before making investment decisions.
