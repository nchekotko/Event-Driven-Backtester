"""
Native extensions for the event-driven backtester.

This package contains high-performance implementations:
- rust/: Rust extensions via PyO3 (event queue, indicators)
- cpp/: C++ extensions via pybind11 (order book)

Build with: python scripts/build_native.py
"""
