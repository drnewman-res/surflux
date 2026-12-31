use nalgebra::{DMatrix, DVector};

/// High-frequency observation-space matrices and residuals.
pub struct ObservationScratch {
    /// Raw observation measurements or residuals vector (M x 1).
    pub y: DVector<f64>,
    /// Measurement Jacobian mapping state-space to observation-space (M x D).
    pub h: DMatrix<f64>,
    /// Measurement noise covariance matrix (M x M).
    pub r: DMatrix<f64>,
    /// Compacted active-core measurement noise covariance matrix (M_s x M_s).
    pub active_r: DMatrix<f64>,
}

/// Read-only snapshots preserved across an epoch for telemetry and GN anchors.
pub struct EpochCaches {
    /// Unmasked a priori innovation vector preserved for NIS telemetry.
    pub prior_innovation: DVector<f64>,
    /// Clean, unmutated copy of P_prior preserved for NIS and D_KL telemetry.
    pub p_prior: DMatrix<f64>,
    /// Uninflated Eulerian x_prior preserved for D_KL telemetry.
    pub x_prior: DVector<f64>,
}

/// Ephemeral linear algebra, WLS, and state-transition registers.
pub struct SolverScratch {
    /// LU factorization register sized for observation dimensions (M x M).
    pub lu_obs: DMatrix<f64>,
    /// LU factorization register sized for state dimensions (D x D).
    pub lu_state: DMatrix<f64>,
    /// Universal row-swap pivot index array (max(D, M)).
    pub lu_pivots: Vec<usize>,
    /// Right-hand side vector of linear normal equations (D x 1).
    pub vector_b: DVector<f64>,
    /// Step differential variation vector, e.g., Gauss-Newton increment (D x 1).
    pub delta_x: DVector<f64>,
    /// Transient measurement-space weighting vector (M x 1).
    pub transient_obs: DVector<f64>,
    /// Primary normal equations matrix (`X^T * X`) for WLS regressions (D x D).
    pub matrix_a: DMatrix<f64>,
    /// Cached single-epoch WLS covariance `(H_s^T R^-1 H_s)^-1` for WLS-anchored fading.
    pub p_wls: DMatrix<f64>,
    /// Predicted or adjusted state vector update cache (D x 1).
    pub scratch_x: DVector<f64>,
    /// Discrete system state transition matrix F (D x D).
    pub transition_matrix: DMatrix<f64>,
    /// General-purpose square state-dimension scratch pad (D x D).
    pub state_dim_scratch: DMatrix<f64>,
}

/// Kalman gain and covariance assembly buffers (Joseph & Woodbury paths).
pub struct UpdateScratch {
    /// Innovation covariance matrix S = H * P * H^T + R (M x M).
    pub s: DMatrix<f64>,
    /// Cached product H * P (M x D).
    pub hp: DMatrix<f64>,
    /// Cached product P * H^T or K * R (D x M).
    pub p_ht: DMatrix<f64>,
    /// Computed Kalman Gain matrix K (D x M).
    pub k: DMatrix<f64>,
    /// Transient intermediate product K * H or I - K * H (D x D).
    pub kh: DMatrix<f64>,
    /// Complete a posteriori covariance buffer before symmetry locking (D x D).
    pub p_updated: DMatrix<f64>,
    /// Inverse of prior covariance `P_prior^-1` for Woodbury update (D x D).
    pub w_inv_p: DMatrix<f64>,
    /// Transposed measurement matrix scaled by inverse noise `H^T * R^-1` (D x M).
    pub w_ht_r_inv: DMatrix<f64>,
    /// State-space precision core `P_prior^-1 + H^T * R^-1 * H` (D x D).
    pub w_mid_inv: DMatrix<f64>,
}

/// Eulerian/Lagrangian coordinate-frame projection buffers.
pub struct FrameShiftScratch {
    /// Unwound Eulerian-frame state coefficients (D x 1).
    pub x_eulerian: DVector<f64>,
    /// Unwound Eulerian-frame covariance matrix (D x D).
    pub p_eulerian: DMatrix<f64>,
    /// Difference vector x_eulerian - x_wls during adaptive fading checks (D x 1).
    pub delta_view: DVector<f64>,
    /// Spatial coordinate-shift Jacobian J_shift(±v * dt) for frame projections (D x D).
    pub shift_jacobian: DMatrix<f64>,
}

/// # Reusable Cache-Aligned Thread Workspace
pub struct FilterWorkspace {
    pub obs: ObservationScratch,
    pub caches: EpochCaches,
    pub solver: SolverScratch,
    pub update: UpdateScratch,
    pub frame: FrameShiftScratch,
}

impl FilterWorkspace {
    /// Allocates all reusable state-space and observation-space scratch matrices upfront.
    pub fn new(state_dim: usize, observation_dim: usize) -> Self {
        let max_pivot_len = state_dim.max(observation_dim);
        Self {
            obs: ObservationScratch {
                y: DVector::zeros(observation_dim),
                h: DMatrix::zeros(observation_dim, state_dim),
                r: DMatrix::zeros(observation_dim, observation_dim),
                active_r: DMatrix::zeros(observation_dim, observation_dim),
            },
            caches: EpochCaches {
                prior_innovation: DVector::zeros(observation_dim),
                p_prior: DMatrix::zeros(state_dim, state_dim),
                x_prior: DVector::zeros(state_dim),
            },
            solver: SolverScratch {
                lu_obs: DMatrix::zeros(observation_dim, observation_dim),
                lu_state: DMatrix::zeros(state_dim, state_dim),
                lu_pivots: vec![0; max_pivot_len],
                vector_b: DVector::zeros(state_dim),
                delta_x: DVector::zeros(state_dim),
                transient_obs: DVector::zeros(observation_dim),
                matrix_a: DMatrix::zeros(state_dim, state_dim),
                p_wls: DMatrix::zeros(state_dim, state_dim),
                scratch_x: DVector::zeros(state_dim),
                transition_matrix: DMatrix::zeros(state_dim, state_dim),
                state_dim_scratch: DMatrix::zeros(state_dim, state_dim),
            },
            update: UpdateScratch {
                s: DMatrix::zeros(observation_dim, observation_dim),
                hp: DMatrix::zeros(observation_dim, state_dim),
                p_ht: DMatrix::zeros(state_dim, observation_dim),
                k: DMatrix::zeros(state_dim, observation_dim),
                kh: DMatrix::zeros(state_dim, state_dim),
                p_updated: DMatrix::zeros(state_dim, state_dim),
                w_inv_p: DMatrix::zeros(state_dim, state_dim),
                w_ht_r_inv: DMatrix::zeros(state_dim, observation_dim),
                w_mid_inv: DMatrix::zeros(state_dim, state_dim),
            },
            frame: FrameShiftScratch {
                x_eulerian: DVector::zeros(state_dim),
                p_eulerian: DMatrix::zeros(state_dim, state_dim),
                delta_view: DVector::zeros(state_dim),
                shift_jacobian: DMatrix::zeros(state_dim, state_dim),
            },
        }
    }
}
