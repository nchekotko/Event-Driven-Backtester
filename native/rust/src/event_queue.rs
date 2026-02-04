//! High-performance event queue using Rust's BinaryHeap.
//!
//! This implementation holds Python Event objects directly via PyO3,
//! extracting only the timestamp for comparison to minimize overhead.

use pyo3::prelude::*;
use pyo3::types::PyAny;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Wrapper around Python Event object for heap ordering.
struct EventWrapper {
    /// Timestamp in nanoseconds since epoch for comparison
    timestamp_ns: i64,
    /// Counter for stable FIFO ordering when timestamps match
    counter: u64,
    /// The actual Python Event object
    event: PyObject,
}

impl Eq for EventWrapper {}

impl PartialEq for EventWrapper {
    fn eq(&self, other: &Self) -> bool {
        self.timestamp_ns == other.timestamp_ns && self.counter == other.counter
    }
}

impl Ord for EventWrapper {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap (earliest timestamp first)
        other
            .timestamp_ns
            .cmp(&self.timestamp_ns)
            .then_with(|| other.counter.cmp(&self.counter))
    }
}

impl PartialOrd for EventWrapper {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Extract timestamp from Python datetime object as nanoseconds since epoch.
fn extract_timestamp_ns(py: Python<'_>, timestamp: &Bound<'_, PyAny>) -> PyResult<i64> {
    // Call timestamp() method on datetime object to get Unix timestamp as float
    let ts_float: f64 = timestamp.call_method0("timestamp")?.extract()?;
    // Convert to nanoseconds
    Ok((ts_float * 1_000_000_000.0) as i64)
}

/// High-performance priority queue for events ordered by timestamp.
///
/// Uses Rust's BinaryHeap for O(log n) push/pop operations.
/// Events with the same timestamp are processed in FIFO order.
///
/// # Example
/// ```python
/// from native.rust._backtester import RustEventQueue
///
/// queue = RustEventQueue()
/// queue.put(event)
/// event = queue.get()
/// ```
#[pyclass]
pub struct RustEventQueue {
    heap: BinaryHeap<EventWrapper>,
    counter: u64,
    processed_count: u64,
}

#[pymethods]
impl RustEventQueue {
    /// Create a new empty event queue.
    #[new]
    pub fn new() -> Self {
        RustEventQueue {
            heap: BinaryHeap::new(),
            counter: 0,
            processed_count: 0,
        }
    }

    /// Add an event to the queue.
    ///
    /// Time complexity: O(log n)
    ///
    /// # Arguments
    /// * `event` - Python Event object with a `timestamp` attribute
    pub fn put(&mut self, py: Python<'_>, event: PyObject) -> PyResult<()> {
        // Extract timestamp from Python Event object
        let timestamp_attr = event.getattr(py, "timestamp")?;
        let timestamp_ns = extract_timestamp_ns(py, timestamp_attr.bind(py))?;

        self.heap.push(EventWrapper {
            timestamp_ns,
            counter: self.counter,
            event,
        });
        self.counter += 1;
        Ok(())
    }

    /// Remove and return the earliest event.
    ///
    /// Time complexity: O(log n)
    ///
    /// Returns None if queue is empty.
    pub fn get(&mut self, _py: Python<'_>) -> Option<PyObject> {
        match self.heap.pop() {
            Some(wrapper) => {
                self.processed_count += 1;
                Some(wrapper.event)
            }
            None => None,
        }
    }

    /// Look at the earliest event without removing it.
    ///
    /// Time complexity: O(1)
    ///
    /// Returns None if queue is empty.
    pub fn peek(&self, _py: Python<'_>) -> Option<PyObject> {
        self.heap.peek().map(|w| w.event.clone())
    }

    /// Get the timestamp of the earliest event in nanoseconds.
    ///
    /// Time complexity: O(1)
    ///
    /// Returns None if queue is empty.
    pub fn peek_time_ns(&self) -> Option<i64> {
        self.heap.peek().map(|w| w.timestamp_ns)
    }

    /// Add multiple events to the queue efficiently.
    ///
    /// For large batches, this can be more efficient than
    /// individual put() calls.
    pub fn put_batch(&mut self, py: Python<'_>, events: Vec<PyObject>) -> PyResult<()> {
        for event in events {
            self.put(py, event)?;
        }
        Ok(())
    }

    /// Remove all events from the queue.
    pub fn clear(&mut self) {
        self.heap.clear();
        self.counter = 0;
    }

    /// Return the number of events in the queue.
    #[getter]
    pub fn size(&self) -> usize {
        self.heap.len()
    }

    /// Check if the queue is empty.
    #[getter]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Return total number of events ever added to the queue.
    #[getter]
    pub fn total_events_added(&self) -> u64 {
        self.counter
    }

    /// Return number of events that have been processed (removed).
    #[getter]
    pub fn processed_count(&self) -> u64 {
        self.processed_count
    }

    /// Python __len__ method.
    fn __len__(&self) -> usize {
        self.heap.len()
    }

    /// Python __bool__ method.
    fn __bool__(&self) -> bool {
        !self.heap.is_empty()
    }

    /// Python __repr__ method.
    fn __repr__(&self) -> String {
        format!(
            "RustEventQueue(size={}, total_added={}, processed={})",
            self.heap.len(),
            self.counter,
            self.processed_count
        )
    }
}

impl Default for RustEventQueue {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_queue_ordering() {
        // Unit tests for queue would require Python runtime
        // These are placeholder tests
        let queue = RustEventQueue::new();
        assert!(queue.is_empty);
        assert_eq!(queue.size, 0);
    }
}
