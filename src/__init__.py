"""
Event-Driven Backtesting Framework

A production-grade backtesting framework for quantitative trading strategies
with realistic execution simulation, risk management, and comprehensive analytics.

Features optional high-performance native extensions in Rust and C++:
- Rust EventQueue: 10-20x faster than Python heapq
- Rust Indicators: 15-30x faster than NumPy
- C++ OrderBook: Realistic tick-level execution simulation

Build native extensions with: python scripts/build_native.py
"""

__version__ = "0.1.0"
__author__ = "Nikolay"

from src.core.events import (
    Event,
    MarketEvent,
    BarEvent,
    TickEvent,
    SignalEvent,
    OrderEvent,
    FillEvent,
)
from src.core.event_queue import EventQueue
from src.portfolio.portfolio import Portfolio, Position
from src.strategies.base import Strategy
from src.execution.handler import ExecutionHandler, SimulatedExecutionHandler
from src.risk.manager import RiskManager
from src.analytics.performance import PerformanceAnalyzer
from src.core.backtester import Backtester


def check_native_extensions() -> dict:
    """
    Check which native extensions are available.

    Returns:
        Dictionary with extension availability status:
        - rust_event_queue: Rust-based priority queue
        - rust_indicators: Rust-based technical indicators
        - cpp_orderbook: C++-based order book simulation
    """
    status = {
        'rust_event_queue': False,
        'rust_indicators': False,
        'cpp_orderbook': False,
    }

    try:
        from native.rust._backtester import RustEventQueue
        status['rust_event_queue'] = True
    except ImportError:
        pass

    try:
        from native.rust._backtester import sma, ema, rsi
        status['rust_indicators'] = True
    except ImportError:
        pass

    try:
        from native.cpp._cpp_orderbook import OrderBook
        status['cpp_orderbook'] = True
    except ImportError:
        pass

    return status


def print_native_status() -> None:
    """Print native extension availability in a formatted table."""
    status = check_native_extensions()

    print("Native Extension Status")
    print("-" * 50)
    print(f"{'Extension':<25} {'Status':<15} {'Speedup':<10}")
    print("-" * 50)

    extensions = [
        ('rust_event_queue', 'Rust EventQueue', '10-20x'),
        ('rust_indicators', 'Rust Indicators', '15-30x'),
        ('cpp_orderbook', 'C++ OrderBook', 'N/A'),
    ]

    for key, name, speedup in extensions:
        available = status.get(key, False)
        status_str = "[OK]" if available else "[--]"
        print(f"{name:<25} {status_str:<15} {speedup:<10}")

    print("-" * 50)

    # Print summary
    available_count = sum(1 for v in status.values() if v)
    total_count = len(status)
    print(f"Available: {available_count}/{total_count}")

    if available_count < total_count:
        print("\nTo build missing extensions: python scripts/build_native.py")


__all__ = [
    # Events
    "Event",
    "MarketEvent",
    "BarEvent",
    "TickEvent",
    "SignalEvent",
    "OrderEvent",
    "FillEvent",
    "EventQueue",
    # Core
    "Portfolio",
    "Position",
    "Strategy",
    "ExecutionHandler",
    "SimulatedExecutionHandler",
    "RiskManager",
    "PerformanceAnalyzer",
    "Backtester",
    # Native extension utilities
    "check_native_extensions",
    "print_native_status",
]
