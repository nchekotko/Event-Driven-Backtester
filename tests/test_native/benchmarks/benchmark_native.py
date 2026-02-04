"""
Performance benchmarks for native vs Python implementations.

Run with: pytest tests/test_native/benchmarks/benchmark_native.py -v
Or standalone: python tests/test_native/benchmarks/benchmark_native.py
"""

import time
from datetime import datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import numpy as np

# Import implementations
from src.core.events import BarEvent
from src.core.event_queue import EventQueue, PythonEventQueue
from src.strategies.indicators import (
    sma, ema, rsi, bollinger_bands,
    _numpy_sma, _numpy_ema, _numpy_rsi, _numpy_bollinger_bands,
    HAS_RUST_INDICATORS,
)
from src.execution.orderbook_handler import (
    PythonOrderBook,
    HAS_CPP_ORDERBOOK,
)

# Check Rust availability
try:
    from native.rust._backtester import RustEventQueue
    HAS_RUST_QUEUE = True
except ImportError:
    HAS_RUST_QUEUE = False

# Check C++ availability
try:
    from native.cpp._cpp_orderbook import OrderBook as CppOrderBook
    HAS_CPP = True
except ImportError:
    HAS_CPP = False


def create_test_events(n: int):
    """Create n test events."""
    base_time = datetime(2023, 1, 1, 9, 30)
    events = []
    for i in range(n):
        events.append(BarEvent(
            timestamp=base_time + timedelta(minutes=i),
            event_id=uuid4(),
            symbol='AAPL',
            open=Decimal('150.00'),
            high=Decimal('151.00'),
            low=Decimal('149.00'),
            close=Decimal('150.50'),
            volume=10000,
        ))
    return events


def benchmark_event_queue():
    """Benchmark event queue implementations."""
    print("\n" + "=" * 70)
    print("EVENT QUEUE BENCHMARKS")
    print("=" * 70)

    sizes = [1000, 10000, 100000]

    for size in sizes:
        events = create_test_events(size)

        # Python benchmark
        start = time.perf_counter()
        py_queue = PythonEventQueue()
        for event in events:
            py_queue.put(event)
        while py_queue.get() is not None:
            pass
        python_time = time.perf_counter() - start

        # Rust benchmark (if available)
        if HAS_RUST_QUEUE:
            start = time.perf_counter()
            rust_queue = EventQueue(use_native=True)
            for event in events:
                rust_queue.put(event)
            while rust_queue.get() is not None:
                pass
            rust_time = time.perf_counter() - start

            speedup = python_time / rust_time
            print(f"Queue {size:>7} events: Python {python_time:.4f}s, "
                  f"Rust {rust_time:.4f}s, Speedup: {speedup:.1f}x")
        else:
            print(f"Queue {size:>7} events: Python {python_time:.4f}s, "
                  f"Rust [not available]")


def benchmark_indicators():
    """Benchmark technical indicator implementations."""
    print("\n" + "=" * 70)
    print("TECHNICAL INDICATORS BENCHMARKS")
    print("=" * 70)

    sizes = [10000, 100000, 1000000]
    iterations = 10

    for size in sizes:
        np.random.seed(42)
        prices = np.random.randn(size).cumsum() + 100

        # SMA benchmark
        start = time.perf_counter()
        for _ in range(iterations):
            _numpy_sma(prices, 20)
        numpy_sma_time = time.perf_counter() - start

        if HAS_RUST_INDICATORS:
            start = time.perf_counter()
            for _ in range(iterations):
                sma(prices, 20, use_native=True)
            rust_sma_time = time.perf_counter() - start

            sma_speedup = numpy_sma_time / rust_sma_time
            print(f"SMA {size:>7} prices: NumPy {numpy_sma_time:.4f}s, "
                  f"Rust {rust_sma_time:.4f}s, Speedup: {sma_speedup:.1f}x")
        else:
            print(f"SMA {size:>7} prices: NumPy {numpy_sma_time:.4f}s, "
                  f"Rust [not available]")

        # RSI benchmark
        start = time.perf_counter()
        for _ in range(iterations):
            _numpy_rsi(prices, 14)
        numpy_rsi_time = time.perf_counter() - start

        if HAS_RUST_INDICATORS:
            start = time.perf_counter()
            for _ in range(iterations):
                rsi(prices, 14, use_native=True)
            rust_rsi_time = time.perf_counter() - start

            rsi_speedup = numpy_rsi_time / rust_rsi_time
            print(f"RSI {size:>7} prices: NumPy {numpy_rsi_time:.4f}s, "
                  f"Rust {rust_rsi_time:.4f}s, Speedup: {rsi_speedup:.1f}x")
        else:
            print(f"RSI {size:>7} prices: NumPy {numpy_rsi_time:.4f}s, "
                  f"Rust [not available]")

        # Bollinger Bands benchmark
        start = time.perf_counter()
        for _ in range(iterations):
            _numpy_bollinger_bands(prices, 20, 2.0)
        numpy_bb_time = time.perf_counter() - start

        if HAS_RUST_INDICATORS:
            start = time.perf_counter()
            for _ in range(iterations):
                bollinger_bands(prices, 20, 2.0, use_native=True)
            rust_bb_time = time.perf_counter() - start

            bb_speedup = numpy_bb_time / rust_bb_time
            print(f"BB  {size:>7} prices: NumPy {numpy_bb_time:.4f}s, "
                  f"Rust {rust_bb_time:.4f}s, Speedup: {bb_speedup:.1f}x")
        else:
            print(f"BB  {size:>7} prices: NumPy {numpy_bb_time:.4f}s, "
                  f"Rust [not available]")

        print()


def benchmark_orderbook():
    """Benchmark order book implementations."""
    print("\n" + "=" * 70)
    print("ORDER BOOK BENCHMARKS")
    print("=" * 70)

    n_updates = 10000
    n_orders = 1000

    # Generate random prices and quantities
    np.random.seed(42)
    bid_prices = 100 - np.random.rand(n_updates) * 0.5
    ask_prices = 100 + np.random.rand(n_updates) * 0.5
    quantities = np.random.randint(100, 10000, n_updates)

    # Python benchmark - updates
    py_book = PythonOrderBook('TEST', 0.01)
    start = time.perf_counter()
    for i in range(n_updates):
        py_book.set_bid(bid_prices[i], quantities[i])
        py_book.set_ask(ask_prices[i], quantities[i])
    python_update_time = time.perf_counter() - start

    # Python benchmark - market orders
    start = time.perf_counter()
    for i in range(n_orders):
        py_book.submit_market_order(i, i % 2 == 0, 100)
    python_order_time = time.perf_counter() - start

    if HAS_CPP:
        # C++ benchmark - updates
        cpp_book = CppOrderBook('TEST', 0.01)
        start = time.perf_counter()
        for i in range(n_updates):
            cpp_book.set_bid(bid_prices[i], int(quantities[i]))
            cpp_book.set_ask(ask_prices[i], int(quantities[i]))
        cpp_update_time = time.perf_counter() - start

        # C++ benchmark - market orders
        start = time.perf_counter()
        for i in range(n_orders):
            cpp_book.submit_market_order(i, i % 2 == 0, 100)
        cpp_order_time = time.perf_counter() - start

        update_speedup = python_update_time / cpp_update_time
        order_speedup = python_order_time / cpp_order_time

        print(f"Book updates ({n_updates}): Python {python_update_time:.4f}s, "
              f"C++ {cpp_update_time:.4f}s, Speedup: {update_speedup:.1f}x")
        print(f"Market orders ({n_orders}): Python {python_order_time:.4f}s, "
              f"C++ {cpp_order_time:.4f}s, Speedup: {order_speedup:.1f}x")
    else:
        print(f"Book updates ({n_updates}): Python {python_update_time:.4f}s, "
              f"C++ [not available]")
        print(f"Market orders ({n_orders}): Python {python_order_time:.4f}s, "
              f"C++ [not available]")


def print_summary():
    """Print summary of available extensions."""
    print("\n" + "=" * 70)
    print("NATIVE EXTENSION AVAILABILITY")
    print("=" * 70)
    print(f"  Rust Event Queue:    {'[OK]' if HAS_RUST_QUEUE else '[--]'}")
    print(f"  Rust Indicators:     {'[OK]' if HAS_RUST_INDICATORS else '[--]'}")
    print(f"  C++ Order Book:      {'[OK]' if HAS_CPP else '[--]'}")
    print()

    if not (HAS_RUST_QUEUE and HAS_RUST_INDICATORS and HAS_CPP):
        print("To build missing extensions: python scripts/build_native.py")
        print()


def main():
    """Run all benchmarks."""
    print_summary()
    benchmark_event_queue()
    benchmark_indicators()
    benchmark_orderbook()

    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
