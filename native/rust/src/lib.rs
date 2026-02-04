//! High-performance native extensions for event-driven backtester.
//!
//! This module provides Rust implementations of performance-critical components:
//! - EventQueue: Priority queue using BinaryHeap (10-20x faster than Python heapq)
//! - Technical Indicators: SMA, EMA, RSI, Bollinger Bands (15-30x faster than NumPy)

use pyo3::prelude::*;

mod event_queue;
mod indicators;

use event_queue::RustEventQueue;

/// Native extensions module for the backtester.
#[pymodule]
fn _backtester(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Event Queue
    m.add_class::<RustEventQueue>()?;

    // Technical Indicators
    m.add_function(wrap_pyfunction!(indicators::sma, m)?)?;
    m.add_function(wrap_pyfunction!(indicators::ema, m)?)?;
    m.add_function(wrap_pyfunction!(indicators::rsi, m)?)?;
    m.add_function(wrap_pyfunction!(indicators::bollinger_bands, m)?)?;
    m.add_function(wrap_pyfunction!(indicators::macd, m)?)?;
    m.add_function(wrap_pyfunction!(indicators::atr, m)?)?;

    Ok(())
}
