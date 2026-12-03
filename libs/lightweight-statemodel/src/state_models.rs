use nalgebra::{DMatrix, DVector};
use thiserror::Error;
use crate::system_models::KinematicSurfaceSchema;

/// Structural errors related to state-space initialization and bounds.
#[derive(Error, Debug, PartialEq, Clone, Copy)]
pub enum StateError {
    #[error("Dimension mismatch: State vector length ({vector_len}) must match covariance matrix dimensions ({matrix_rows}x{matrix_cols})")]
    DimensionMismatch {
        vector_len: usize,
        matrix_rows: usize,
        matrix_cols: usize,
    },
}

/// The persistent memory block for a single grid cell.
#[derive(Debug, Clone)]
pub struct LightweightStateModel {
    pub x: DVector<f64>,
    pub p: DMatrix<f64>,
}

impl LightweightStateModel {
    /// Safe constructor enforcing that state and covariance boundaries match at runtime.
    pub fn new(x: DVector<f64>, p: DMatrix<f64>) -> Result<Self, StateError> {
        let len = x.len();
        if p.nrows() != len || p.ncols() != len {
            return Err(StateError::DimensionMismatch {
                vector_len: len,
                matrix_rows: p.nrows(),
                matrix_cols: p.ncols(),
            })
        }
        Ok(Self { x, p })
    }

    /// Schema constructor allocates the correct memory dimensions 
    /// from a `KinematicSurfaceSchema`` description.
    pub fn from_schema(schema: &KinematicSurfaceSchema) -> Self {
        let dim = schema.calculate_total_state_dimension();
        Self {
            x: DVector::zeros(dim),
            p: DMatrix::identity(dim, dim),
        }
    }

    /// Synchronizes the upper and lower matrix triangles to prevent numerical rounding drift.
    /// Computes the arithmetic mean of both triangles to cancel out floating-point rounding.
    #[inline]
    pub fn enforce_covariance_symmetry(&mut self) {
        let dim = self.p.nrows();
        for c in 1..dim {
            for r in 0..c {
                let averaged_variance = (self.p[(r, c)] + self.p[(c, r)]) * 0.5;
                self.p[(r, c)] = averaged_variance;
                self.p[(c, r)] = averaged_variance;
            }
        }
    }
}
