"""
Technical indicators with optional Rust acceleration.

Provides drop-in replacements for NumPy-based calculations
with automatic fallback to Python implementations.

All functions accept NumPy arrays and return NumPy arrays.
When Rust is available, performance is typically 15-30x faster
than pure NumPy implementations.

Example:
    >>> from src.strategies.indicators import sma, rsi, bollinger_bands
    >>> import numpy as np
    >>>
    >>> prices = np.array([100.0, 101.0, 102.0, 101.5, 103.0])
    >>> print(sma(prices, period=3))
    >>> print(rsi(prices, period=14))
    >>> upper, middle, lower = bollinger_bands(prices, period=20)
"""

from typing import Tuple

import numpy as np

# Try to import Rust indicators
try:
    from native.rust._backtester import (
        sma as _rust_sma,
        ema as _rust_ema,
        rsi as _rust_rsi,
        bollinger_bands as _rust_bollinger_bands,
        macd as _rust_macd,
        atr as _rust_atr,
    )
    HAS_RUST_INDICATORS = True
except ImportError:
    HAS_RUST_INDICATORS = False


# ==================== NumPy Fallback Implementations ====================


def _numpy_sma(prices: np.ndarray, period: int) -> np.ndarray:
    """Pure NumPy SMA implementation."""
    n = len(prices)
    result = np.full(n, np.nan, dtype=np.float64)

    if period == 0 or period > n:
        return result

    # Use cumsum for efficient rolling sum
    cumsum = np.cumsum(prices)
    result[period - 1:] = (
        cumsum[period - 1:] - np.concatenate([[0], cumsum[:-period]])
    ) / period

    return result


def _numpy_ema(prices: np.ndarray, period: int) -> np.ndarray:
    """Pure NumPy EMA implementation."""
    n = len(prices)
    result = np.full(n, np.nan, dtype=np.float64)

    if period == 0 or period > n:
        return result

    alpha = 2.0 / (period + 1)

    # Initialize with SMA
    result[period - 1] = np.mean(prices[:period])

    # EMA calculation
    for i in range(period, n):
        result[i] = alpha * prices[i] + (1 - alpha) * result[i - 1]

    return result


def _numpy_rsi(prices: np.ndarray, period: int) -> np.ndarray:
    """Pure NumPy RSI implementation using Wilder's smoothing."""
    n = len(prices)
    result = np.full(n, np.nan, dtype=np.float64)

    if period == 0 or period >= n:
        return result

    # Calculate price changes
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    # Initial averages
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    # First RSI
    rs = avg_gain / avg_loss if avg_loss != 0 else 100.0
    result[period] = 100.0 - (100.0 / (1.0 + rs))

    # Subsequent values using Wilder's smoothing
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        rs = avg_gain / avg_loss if avg_loss != 0 else 100.0
        result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


def _numpy_bollinger_bands(
    prices: np.ndarray,
    period: int,
    num_std: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy Bollinger Bands implementation."""
    n = len(prices)
    upper = np.full(n, np.nan, dtype=np.float64)
    middle = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)

    if period == 0 or period > n:
        return upper, middle, lower

    # Calculate rolling mean and std
    for i in range(period - 1, n):
        window = prices[i + 1 - period:i + 1]
        mean = np.mean(window)
        std = np.std(window)  # population std

        middle[i] = mean
        upper[i] = mean + num_std * std
        lower[i] = mean - num_std * std

    return upper, middle, lower


def _numpy_macd(
    prices: np.ndarray,
    fast_period: int,
    slow_period: int,
    signal_period: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy MACD implementation."""
    n = len(prices)
    macd_line = np.full(n, np.nan, dtype=np.float64)
    signal_line = np.full(n, np.nan, dtype=np.float64)
    histogram = np.full(n, np.nan, dtype=np.float64)

    if slow_period == 0 or slow_period > n or fast_period >= slow_period:
        return macd_line, signal_line, histogram

    # Calculate fast and slow EMAs
    fast_ema = _numpy_ema(prices, fast_period)
    slow_ema = _numpy_ema(prices, slow_period)

    # MACD line
    macd_line = fast_ema - slow_ema

    # Signal line (EMA of MACD)
    valid_macd = macd_line[~np.isnan(macd_line)]
    if len(valid_macd) >= signal_period:
        signal_start = np.where(~np.isnan(macd_line))[0][0]
        signal_ema = _numpy_ema(valid_macd, signal_period)

        # Map back to original indices
        valid_signal = ~np.isnan(signal_ema)
        signal_indices = np.where(~np.isnan(macd_line))[0][valid_signal]
        signal_line[signal_indices] = signal_ema[valid_signal]

    # Histogram
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def _numpy_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int
) -> np.ndarray:
    """Pure NumPy ATR implementation."""
    n = len(high)
    result = np.full(n, np.nan, dtype=np.float64)

    if period == 0 or period >= n:
        return result

    # Calculate True Range
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = high[0] - low[0]

    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)

    # Initial ATR (simple average)
    result[period - 1] = np.mean(tr[:period])

    # Subsequent ATR using Wilder's smoothing
    for i in range(period, n):
        result[i] = (result[i - 1] * (period - 1) + tr[i]) / period

    return result


# ==================== Public API ====================


def sma(
    prices: np.ndarray,
    period: int,
    use_native: bool = True
) -> np.ndarray:
    """
    Calculate Simple Moving Average.

    Args:
        prices: NumPy array of prices
        period: SMA period (window size)
        use_native: Use Rust implementation if available

    Returns:
        NumPy array with SMA values (NaN for insufficient data)

    Example:
        >>> prices = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> sma(prices, 3)  # [nan, nan, 2.0, 3.0, 4.0]
    """
    prices = np.asarray(prices, dtype=np.float64)
    if HAS_RUST_INDICATORS and use_native:
        return _rust_sma(prices, period)
    return _numpy_sma(prices, period)


def ema(
    prices: np.ndarray,
    period: int,
    use_native: bool = True
) -> np.ndarray:
    """
    Calculate Exponential Moving Average.

    Uses the standard EMA formula: EMA = alpha * price + (1 - alpha) * prev_EMA
    where alpha = 2 / (period + 1)

    Args:
        prices: NumPy array of prices
        period: EMA period (used to calculate smoothing factor)
        use_native: Use Rust implementation if available

    Returns:
        NumPy array with EMA values (NaN for insufficient data)
    """
    prices = np.asarray(prices, dtype=np.float64)
    if HAS_RUST_INDICATORS and use_native:
        return _rust_ema(prices, period)
    return _numpy_ema(prices, period)


def rsi(
    prices: np.ndarray,
    period: int = 14,
    use_native: bool = True
) -> np.ndarray:
    """
    Calculate Relative Strength Index (RSI).

    Uses Wilder's smoothing method (exponential smoothing with alpha = 1/period).

    Args:
        prices: NumPy array of prices
        period: RSI period (typically 14)
        use_native: Use Rust implementation if available

    Returns:
        NumPy array with RSI values (0-100, NaN for insufficient data)

    Example:
        >>> prices = np.random.randn(100).cumsum() + 100
        >>> rsi_values = rsi(prices, period=14)
    """
    prices = np.asarray(prices, dtype=np.float64)
    if HAS_RUST_INDICATORS and use_native:
        return _rust_rsi(prices, period)
    return _numpy_rsi(prices, period)


def bollinger_bands(
    prices: np.ndarray,
    period: int = 20,
    num_std: float = 2.0,
    use_native: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate Bollinger Bands.

    Args:
        prices: NumPy array of prices
        period: Period for SMA and standard deviation (typically 20)
        num_std: Number of standard deviations for bands (typically 2.0)
        use_native: Use Rust implementation if available

    Returns:
        Tuple of (upper_band, middle_band, lower_band) as NumPy arrays

    Example:
        >>> prices = np.random.randn(100).cumsum() + 100
        >>> upper, middle, lower = bollinger_bands(prices, period=20)
    """
    prices = np.asarray(prices, dtype=np.float64)
    if HAS_RUST_INDICATORS and use_native:
        return _rust_bollinger_bands(prices, period, num_std)
    return _numpy_bollinger_bands(prices, period, num_std)


def macd(
    prices: np.ndarray,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
    use_native: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate Moving Average Convergence Divergence (MACD).

    Args:
        prices: NumPy array of prices
        fast_period: Fast EMA period (typically 12)
        slow_period: Slow EMA period (typically 26)
        signal_period: Signal line EMA period (typically 9)
        use_native: Use Rust implementation if available

    Returns:
        Tuple of (macd_line, signal_line, histogram) as NumPy arrays
    """
    prices = np.asarray(prices, dtype=np.float64)
    if HAS_RUST_INDICATORS and use_native:
        return _rust_macd(prices, fast_period, slow_period, signal_period)
    return _numpy_macd(prices, fast_period, slow_period, signal_period)


def atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
    use_native: bool = True
) -> np.ndarray:
    """
    Calculate Average True Range (ATR).

    Args:
        high: NumPy array of high prices
        low: NumPy array of low prices
        close: NumPy array of close prices
        period: ATR period (typically 14)
        use_native: Use Rust implementation if available

    Returns:
        NumPy array with ATR values
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    if HAS_RUST_INDICATORS and use_native:
        return _rust_atr(high, low, close, period)
    return _numpy_atr(high, low, close, period)


# ==================== Utility Functions ====================


def get_backend() -> str:
    """Return the backend being used ('rust' or 'numpy')."""
    return "rust" if HAS_RUST_INDICATORS else "numpy"


def is_native_available() -> bool:
    """Check if Rust indicators are available."""
    return HAS_RUST_INDICATORS
