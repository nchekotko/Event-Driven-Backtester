"""
Tests for technical indicators with native acceleration.

Verifies that Rust indicators produce results matching NumPy implementations.
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from src.strategies.indicators import (
    sma, ema, rsi, bollinger_bands, macd, atr,
    _numpy_sma, _numpy_ema, _numpy_rsi, _numpy_bollinger_bands,
    HAS_RUST_INDICATORS, get_backend,
)


# Generate test data
np.random.seed(42)
PRICES_SMALL = np.random.randn(100).cumsum() + 100
PRICES_LARGE = np.random.randn(10000).cumsum() + 100


class TestSMA:
    """Test Simple Moving Average."""

    def test_sma_basic(self):
        """Test SMA calculation."""
        prices = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(prices, 3, use_native=False)

        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert_allclose(result[2], 2.0)
        assert_allclose(result[3], 3.0)
        assert_allclose(result[4], 4.0)

    def test_sma_period_larger_than_data(self):
        """Test SMA with period larger than data."""
        prices = np.array([1.0, 2.0, 3.0])
        result = sma(prices, 10, use_native=False)

        assert all(np.isnan(result))

    @pytest.mark.skipif(not HAS_RUST_INDICATORS, reason="Rust not available")
    def test_sma_rust_python_equivalence(self):
        """Test Rust and Python SMA produce same results."""
        rust_result = sma(PRICES_SMALL, 20, use_native=True)
        python_result = _numpy_sma(PRICES_SMALL, 20)

        # Skip NaN values
        valid = ~np.isnan(rust_result) & ~np.isnan(python_result)
        assert_allclose(rust_result[valid], python_result[valid], rtol=1e-10)


class TestEMA:
    """Test Exponential Moving Average."""

    def test_ema_basic(self):
        """Test EMA calculation."""
        prices = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = ema(prices, 3, use_native=False)

        # First values should be NaN
        assert np.isnan(result[0])
        assert np.isnan(result[1])

        # EMA should be defined from period-1
        assert not np.isnan(result[2])

    @pytest.mark.skipif(not HAS_RUST_INDICATORS, reason="Rust not available")
    def test_ema_rust_python_equivalence(self):
        """Test Rust and Python EMA produce same results."""
        rust_result = ema(PRICES_SMALL, 20, use_native=True)
        python_result = _numpy_ema(PRICES_SMALL, 20)

        valid = ~np.isnan(rust_result) & ~np.isnan(python_result)
        assert_allclose(rust_result[valid], python_result[valid], rtol=1e-10)


class TestRSI:
    """Test Relative Strength Index."""

    def test_rsi_basic(self):
        """Test RSI calculation."""
        # Create trending data
        prices = np.array([10, 11, 12, 13, 14, 15, 14, 13, 14, 15, 16, 17, 18, 19, 20])
        result = rsi(prices, period=5, use_native=False)

        # RSI should be between 0 and 100
        valid_result = result[~np.isnan(result)]
        assert all(valid_result >= 0)
        assert all(valid_result <= 100)

    def test_rsi_trending_up(self):
        """Test RSI for strongly trending up market."""
        prices = np.arange(1, 100, dtype=np.float64)  # Strongly trending up
        result = rsi(prices, period=14, use_native=False)

        valid_result = result[~np.isnan(result)]
        # Should be high (approaching 100) for strong uptrend
        assert np.mean(valid_result) > 80

    @pytest.mark.skipif(not HAS_RUST_INDICATORS, reason="Rust not available")
    def test_rsi_rust_python_equivalence(self):
        """Test Rust and Python RSI produce same results."""
        rust_result = rsi(PRICES_SMALL, 14, use_native=True)
        python_result = _numpy_rsi(PRICES_SMALL, 14)

        valid = ~np.isnan(rust_result) & ~np.isnan(python_result)
        assert_allclose(rust_result[valid], python_result[valid], rtol=1e-8)


class TestBollingerBands:
    """Test Bollinger Bands."""

    def test_bollinger_basic(self):
        """Test Bollinger Bands calculation."""
        prices = PRICES_SMALL
        upper, middle, lower = bollinger_bands(prices, period=20, num_std=2.0, use_native=False)

        valid = ~np.isnan(upper)

        # Upper should be above middle
        assert all(upper[valid] >= middle[valid])

        # Lower should be below middle
        assert all(lower[valid] <= middle[valid])

        # Middle should be SMA
        expected_middle = sma(prices, 20, use_native=False)
        assert_allclose(middle[valid], expected_middle[valid], rtol=1e-10)

    @pytest.mark.skipif(not HAS_RUST_INDICATORS, reason="Rust not available")
    def test_bollinger_rust_python_equivalence(self):
        """Test Rust and Python Bollinger Bands produce same results."""
        rust_upper, rust_middle, rust_lower = bollinger_bands(
            PRICES_SMALL, 20, 2.0, use_native=True
        )
        py_upper, py_middle, py_lower = _numpy_bollinger_bands(PRICES_SMALL, 20, 2.0)

        valid = ~np.isnan(rust_upper) & ~np.isnan(py_upper)
        assert_allclose(rust_upper[valid], py_upper[valid], rtol=1e-10)
        assert_allclose(rust_middle[valid], py_middle[valid], rtol=1e-10)
        assert_allclose(rust_lower[valid], py_lower[valid], rtol=1e-10)


class TestBackend:
    """Test backend detection."""

    def test_backend_detection(self):
        """Test backend detection function."""
        backend = get_backend()
        assert backend in ['rust', 'numpy']

    def test_force_numpy_backend(self):
        """Test forcing NumPy backend."""
        result = sma(PRICES_SMALL, 20, use_native=False)
        assert len(result) == len(PRICES_SMALL)


class TestEdgeCases:
    """Test edge cases."""

    def test_empty_array(self):
        """Test with empty array."""
        prices = np.array([])
        result = sma(prices, 10, use_native=False)
        assert len(result) == 0

    def test_single_element(self):
        """Test with single element."""
        prices = np.array([100.0])
        result = sma(prices, 5, use_native=False)
        assert len(result) == 1
        assert np.isnan(result[0])

    def test_period_zero(self):
        """Test with period zero."""
        prices = np.array([1.0, 2.0, 3.0])
        result = sma(prices, 0, use_native=False)
        assert all(np.isnan(result))
