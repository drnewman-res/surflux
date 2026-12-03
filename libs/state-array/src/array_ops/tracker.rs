use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// # Concurrent Progress Tracker
/// 
/// Collect runtime metrics across massive thread pools.
#[derive(Debug, Clone)]
pub struct ArrayProcessingTracker {
    inner: Arc<TrackerSharedState>,
}

#[derive(Debug)]
struct TrackerSharedState {
    total_cells: usize,
    completed_cells: AtomicUsize,
    skipped_cells: AtomicUsize,
    convergence_failures: AtomicUsize,
    matrix_resizes: AtomicUsize,
}

impl ArrayProcessingTracker {
    /// Instantiates a fresh tracking handle with a known global processing envelope.
    pub fn new(total_cells: usize) -> Self {
        Self {
            inner: Arc::new(TrackerSharedState {
                total_cells,
                completed_cells: AtomicUsize::new(0),
                skipped_cells: AtomicUsize::new(0),
                convergence_failures: AtomicUsize::new(0),
                matrix_resizes: AtomicUsize::new(0),
            }),
        }
    }

    // Internal mutators
    #[inline(always)]
    #[doc(hidden)]
    pub fn inc_completed(&self) {
        self.inner.completed_cells.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    #[doc(hidden)]
    pub fn inc_skipped(&self) {
        self.inner.skipped_cells.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    #[doc(hidden)]
    pub fn inc_convergence_failure(&self) {
        self.inner.convergence_failures.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    #[doc(hidden)]
    pub fn inc_matrix_resize(&self) {
        self.inner.matrix_resizes.fetch_add(1, Ordering::Relaxed);
    }

    pub fn total_cells(&self) -> usize {
        self.inner.total_cells
    }

    pub fn completed_cells(&self) -> usize {
        self.inner.completed_cells.load(Ordering::Relaxed)
    }

    pub fn skipped_cells(&self) -> usize {
        self.inner.skipped_cells.load(Ordering::Relaxed)
    }

    pub fn convergence_failures(&self) -> usize {
        self.inner.convergence_failures.load(Ordering::Relaxed)
    }

    pub fn matrix_resizes(&self) -> usize {
        self.inner.matrix_resizes.load(Ordering::Relaxed)
    }

    /// Evaluates the percentage complete based on combinations 
    /// of processed and skipped cell records.
    pub fn progress_percentage(&self) -> f64 {
        let total = self.inner.total_cells;
        if total == 0 {
            return 100.0;
        }
        let current = self.inner.completed_cells.load(Ordering::Relaxed) 
                    + self.inner.skipped_cells.load(Ordering::Relaxed);
        (current as f64 / total as f64) * 100.0
    }
}
