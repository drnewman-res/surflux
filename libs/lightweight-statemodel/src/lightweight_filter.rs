use nalgebra::{DMatrix, DVector};
use thiserror::Error;
use crate::state_models::LightweightStateModel;
use crate::system_models::{SystemModelError, SystemModel, NonLinearPhysicsModel, SurfaceModelSchema};
use crate::observation_models::{ObservationModel, DualApertureWindow, RobustEstimationEngine, ApertureMode};
use crate::telemetry::TelemetryRecord;
use crate::linear_algebra::{InPlaceLUP, InPlaceDeterminant, InPlaceGemm};

#[derive(Error, Debug)]
pub enum FilterError {
    #[error("Dimension mismatch between filter state and model matrices")]
    DimensionMismatch,
    #[error("System model calculation failure: {0}")]
    ModelCalculationFailure(#[from] SystemModelError),
    #[error("Matrix inversion failure: System innovation matrix is singular")]
    SingularMatrix,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimationPolicy {
    pub robust: bool,
    pub k0: f64,
    pub adaptive: bool,
    pub c0: f64,
    pub c1: Option<f64>,
    pub init_p_diag: f64,
}

impl Default for EstimationPolicy {
    fn default() -> Self {
        Self {
            robust: false,
            k0: 2.0,
            adaptive: false,
            c0: 1.0,
            c1: None, // Some(3.0) is a good default if reset is desired. 
            init_p_diag: 10.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonLinearPolicy {
    /// Maximum allowed internal Gauss-Newton alignment loops per cell epoch.
    pub max_iterations: usize,
    /// Convergence threshold for the state adjustment vector norm.
    pub epsilon: f64,
    /// Levenberg-Marquardt regularization term.
    pub lm_lambda: f64,
}

impl Default for NonLinearPolicy {
    fn default() -> Self {
        Self {
            max_iterations: 7,
            epsilon: 1e-4,
            lm_lambda: 1e-5,
        }
    }
}

/// # Reusable Cache-Aligned Thread Workspace
/// Enforces physical layout synchronization matching sequential CPU execution passes.
#[repr(C)]
pub struct FilterWorkspace {
    // Ordering is clustered loosely by access frequency to minimize cache misses.

    // Iterative high frequency cluster (during iekf branch)
    /// Raw observation measurements or residuals vector.
    pub scratch_y: nalgebra::DVector<f64>,
    /// Measurement matrix (Jacobian) mapping state-space to observation-space.
    pub scratch_h: nalgebra::DMatrix<f64>,
    /// Measurement noise covariance matrix.
    pub scratch_r: nalgebra::DMatrix<f64>,
    /// Compacted active-core measurement noise covariance matrix (M_s x M_s).
    pub active_r_scratch: nalgebra::DMatrix<f64>,

    // Core solvers cluster
    /// Preserve prior innovation for telemetry.
    pub prior_innovation: nalgebra::DVector<f64>,
    /// Transient measurement-space weighting register.
    pub transient_obs_scratch: nalgebra::DVector<f64>,
    /// Independent solver register reserved for variable observation sizes (Sized M x M).
    pub lu_obs_scratch: nalgebra::DMatrix<f64>,
    /// Independent solver register reserved for state dimensions (Sized D x D).
    pub lu_state_scratch: nalgebra::DMatrix<f64>,
    /// Universal row swap mapping index array.
    pub lu_pivots: Vec<usize>,
    /// Vector right-hand side of linear normal equations.
    pub vector_b: nalgebra::DVector<f64>,
    /// Step differential variation vector (e.g., Gauss-Newton increment).
    pub delta_x: nalgebra::DVector<f64>,

    // Dependent track cluster (non-Woodbury update)
    /// Innovation Covariance Matrix (S = H*P*H^T + R).
    pub innovation_covariance_s: nalgebra::DMatrix<f64>,
    /// Cached product of the measurement matrix and prior covariance (H * P).
    pub h_times_p_prior: nalgebra::DMatrix<f64>,
    /// Cached product of the prior covariance and transposed measurement matrix (P * H^T).
    pub p_times_ht_prior: nalgebra::DMatrix<f64>,
    /// Computed Kalman Gain Matrix (K).
    pub scratch_k: nalgebra::DMatrix<f64>,
    /// Transient intermediate product of Kalman Gain and measurement matrix (K * H).
    pub k_times_h_scratch: nalgebra::DMatrix<f64>,
    /// Complete a posteriori updated covariance matrix destination before symmetry locking.
    pub p_updated: nalgebra::DMatrix<f64>,

    // Independent path (Woodbury update)
    /// Inverse of the prior covariance matrix (P_prior^-1) computed in state-space.
    pub w_inv_p: nalgebra::DMatrix<f64>,
    /// Transposed measurement matrix scaled by inverse sensor noise (H^T * R^-1).
    pub w_ht_r_inv: nalgebra::DMatrix<f64>,
    /// Middle state-space inversion core matrix (P_prior^-1 + H^T * R^-1 * H).
    pub w_mid_inv: nalgebra::DMatrix<f64>,
    /// General purpose square state-dimension scratch pad.
    pub state_dim_scratch: nalgebra::DMatrix<f64>,

    // Adaptive, telemetry, and transition low frequency cluster
    /// Clean, unmutated copy of P_prior preserved explicitly for telemetry verification.
    pub p_prior_cache: nalgebra::DMatrix<f64>,
    /// Primary Normal equations matrix (X^T * X) for OLS regressions.
    pub matrix_a: nalgebra::DMatrix<f64>,
    /// Dedicated normal matrix block to prevent OLS from corrupting nested matrix_a calls.
    pub nested_normal_matrix: nalgebra::DMatrix<f64>,
    /// Predicted or adjusted state vector update cache.
    pub scratch_x: nalgebra::DVector<f64>,
    /// Discrete system state transition matrix (F).
    pub transition_matrix: nalgebra::DMatrix<f64>,

    // Frame shift very low frequency cluster
    /// Holds the unwound, Eulerian-frame equivalent state coefficients.
    pub alpha_x_eulerian: nalgebra::DVector<f64>,
    /// Holds the unwound, Eulerian-frame equivalent covariance matrix.
    pub alpha_p_eulerian: nalgebra::DMatrix<f64>,
    /// Padded observation container to hold predicted tracking heights.
    pub alpha_obs_heights: nalgebra::DVector<f64>,
    /// Copy of delta_x_view to prevent reference collisions during solve passes.
    pub alpha_delta_view: nalgebra::DVector<f64>,
}

impl FilterWorkspace {
    /// Allocates all reusable state-space and observation-space scratch matrices upfront.
    pub fn new(state_dim: usize, observation_dim: usize) -> Self {
        let max_pivot_len = state_dim.max(observation_dim);
        Self {
            scratch_x: DVector::zeros(state_dim),
            prior_innovation: DVector::zeros(observation_dim),
            state_dim_scratch: DMatrix::zeros(state_dim, state_dim),
            scratch_h: DMatrix::zeros(observation_dim, state_dim),
            scratch_r: DMatrix::zeros(observation_dim, observation_dim),
            active_r_scratch: DMatrix::zeros(observation_dim, observation_dim),
            innovation_covariance_s: DMatrix::zeros(observation_dim, observation_dim),
            scratch_k: DMatrix::zeros(state_dim, observation_dim),
            scratch_y: DVector::zeros(observation_dim),
            h_times_p_prior: DMatrix::zeros(observation_dim, state_dim),
            p_times_ht_prior: DMatrix::zeros(state_dim, observation_dim),
            k_times_h_scratch: DMatrix::zeros(state_dim, state_dim),
            p_updated: DMatrix::zeros(state_dim, state_dim),
            p_prior_cache: DMatrix::zeros(state_dim, state_dim),
            matrix_a: DMatrix::zeros(state_dim, state_dim),
            nested_normal_matrix: DMatrix::zeros(state_dim, state_dim),
            vector_b: DVector::zeros(state_dim),
            delta_x: DVector::zeros(state_dim),
            transient_obs_scratch: DVector::zeros(observation_dim),
            transition_matrix: DMatrix::zeros(state_dim, state_dim),
            w_inv_p: DMatrix::zeros(state_dim, state_dim),
            w_ht_r_inv: DMatrix::zeros(state_dim, observation_dim),
            w_mid_inv: DMatrix::zeros(state_dim, state_dim),
            alpha_x_eulerian: DVector::zeros(state_dim),
            alpha_obs_heights: DVector::zeros(observation_dim),
            alpha_delta_view: DVector::zeros(state_dim),
            alpha_p_eulerian: DMatrix::zeros(state_dim, state_dim),

            lu_state_scratch: DMatrix::zeros(state_dim, state_dim),
            lu_obs_scratch: DMatrix::zeros(observation_dim, observation_dim),
            lu_pivots: vec![0; max_pivot_len],
        }
    }
}

/// Zero-allocation stack context holding sensor variance scalars
/// and prior velocity precision terms for `update_with_translation` Stage 1 parcel registration.
struct AlignmentContext<'a> {
    model_x: &'a DVector<f64>,
    schema: &'a SurfaceModelSchema,
    obs_window: &'a DualApertureWindow,
    policy: &'a EstimationPolicy,
    nl_policy: &'a NonLinearPolicy,
    sx_sq: f64,
    sy_sq: f64,
    sz_sq: f64,
    total_elements: usize,
    n_spatial: usize,
    min_core_hits: usize,
    dt: f64,
    vx_prior: f64,
    vy_prior: f64,
    p_xx: f64,
    p_yy: f64,
    inv_pv_xx: f64,
    inv_pv_xy: f64,
    inv_pv_yy: f64,
    max_vel_x: f64,
    max_vel_y: f64,
}

pub struct LightweightKalmanFilter;

impl LightweightKalmanFilter {
    /// Zeroes out rows of a matrix corresponding to masked-out NoData observations.
    #[inline(always)]
    fn zero_matrix_rows_by_mask(
        valid_mask: &DVector<bool>, 
        matrix: &mut DMatrix<f64>, 
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
    ) {
        let total_elements = aperture.element_count(obs_window);
        for i in 0..total_elements {
            if !valid_mask[i] {
                matrix.row_mut(i).fill(0.0);
            }
        }
    }
    
    /// Zeroes out elements of a vector corresponding to masked-out NoData observations.
    #[inline(always)]
    fn zero_vector_elements_by_mask(
        valid_mask: &DVector<bool>, 
        vector: &mut DVector<f64>, 
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
    ) {
        let total_elements = aperture.element_count(obs_window);
        for i in 0..total_elements {
            if !valid_mask[i] {
                vector[i] = 0.0;
            }
        }
    }

    #[inline(always)]
    fn mask_covariance_rows(
        valid_mask: &DVector<bool>,
        r_mat: &mut DMatrix<f64>,
        total_elements: usize,
    ) {
        for i in 0..total_elements {
            if !valid_mask[i] {
                for j in 0..total_elements {
                    r_mat[(i, j)] = 0.0;
                    r_mat[(j, i)] = 0.0;
                }
                r_mat[(i, i)] = 1.0;
            }
        }
    }

    /// Resolves a diagonal-noise Kalman update in state space using the Woodbury matrix identity.
    #[inline(always)]
    pub fn execute_woodbury_update(
        model: &mut LightweightStateModel,
        ws: &mut FilterWorkspace,
        numerical_floor: f64,
        n_obs: usize,
        lm_lambda: f64
    ) -> Result<(), FilterError> {
        let state_dim = model.x.len();
        
        // Invert prior covariance matrix -> w_inv_p = P^-1
        // Set RHS to identity I_D and copy P into LU scratchpad
        ws.w_inv_p.fill_with_identity();
        ws.lu_state_scratch.view_mut((0, 0), (state_dim, state_dim)).copy_from(&model.p);
        
        // Factorize P = L * U and solve P * (P^-1) = I_D in-place
        InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, state_dim)?;
        InPlaceLUP::solve_matrix(&ws.lu_state_scratch, &mut ws.lu_pivots, state_dim, &mut ws.w_inv_p);

        let max_stable_weight = 1.0 / f64::EPSILON;

        // Compute weighted transpose Jacobian -> w_ht_r_inv = H^T * R^-1 (D x M)
        // Since R is diagonal, column i of (H^T * R^-1) is simply row i of H scaled by (1 / R_ii)
        let mut w_ht_r_inv_active = ws.w_ht_r_inv.view_mut((0, 0), (state_dim, n_obs));
        w_ht_r_inv_active.fill(0.0);

        let h_active_view = ws.scratch_h.view((0, 0), (n_obs, state_dim));
        let r_active_view = ws.scratch_r.view((0, 0), (n_obs, n_obs));

        for i in 0..n_obs {
            let r_ii = r_active_view[(i, i)];
            let w_i = if r_ii <= numerical_floor {
                max_stable_weight
            } else {
                1.0 / r_ii
            };

            // Direct scalar loop avoids nalgebra's non-contiguous stride Vec allocation in .axpy() ---
            for r in 0..state_dim {
                w_ht_r_inv_active[(r, i)] = w_i * h_active_view[(i, r)];
            }
        }

        // Form state-space precision matrix -> M = P^-1 + H^T * R^-1 * H (D x D)
        ws.w_mid_inv.copy_from(&ws.w_inv_p);
        InPlaceGemm::gemm(&mut ws.w_mid_inv, 1.0, &w_ht_r_inv_active, &h_active_view, 1.0);

        // Optional Levenberg-Marquardt damping for non-linear IEKF steps: M <- M + lambda * I_D
        if lm_lambda > 0.0 {
            let mean_diag = (ws.w_mid_inv.trace() / (state_dim.max(1) as f64)).max(1.0);
            let effective_lambda = lm_lambda.max(mean_diag * 1e-11);
            for i in 0..state_dim {
                ws.w_mid_inv[(i, i)] += effective_lambda;
            }
        }

        // Invert midpoint precision matrix to recover posterior covariance -> P_post = M^-1
        ws.state_dim_scratch.fill_with_identity();
        ws.lu_state_scratch.view_mut((0, 0), (state_dim, state_dim)).copy_from(&ws.w_mid_inv);
        
        InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, state_dim)?;
        InPlaceLUP::solve_matrix(&ws.lu_state_scratch, &mut ws.lu_pivots, state_dim, &mut ws.state_dim_scratch);
        
        // Compute Woodbury Kalman Gain -> K = P_post * (H^T * R^-1) (D x M)
        let mut scratch_k_active = ws.scratch_k.view_mut((0, 0), (state_dim, n_obs));
        InPlaceGemm::gemm(&mut scratch_k_active, 1.0, &ws.state_dim_scratch, &w_ht_r_inv_active, 0.0);

        // Compute state correction -> dx = K * y (D x 1)
        let scratch_y_active = ws.scratch_y.rows(0, n_obs);
        ws.scratch_x.gemv(1.0, &scratch_k_active, &scratch_y_active, 0.0);
        
        // Apply state increment and commit posterior covariance: x <- x + dx, P <- P_post
        model.x += &ws.scratch_x;
        model.p.copy_from(&ws.state_dim_scratch); 
        model.enforce_covariance_symmetry();

        Ok(())
    }

    /// Resolves a dense observation-space Kalman update using the Joseph-stabilized covariance form.
    #[inline(always)]
    pub fn execute_joseph_update(
        model: &mut LightweightStateModel,
        ws: &mut FilterWorkspace,
        total_elements: usize,
    ) -> Result<(), FilterError> {
        let state_dim = model.x.len();
        let h_active = ws.scratch_h.view((0, 0), (total_elements, state_dim));
        let r_active = ws.scratch_r.view((0, 0), (total_elements, total_elements));
        let mut hp_active = ws.h_times_p_prior.view_mut((0, 0), (total_elements, state_dim));
        let mut s_active = ws.innovation_covariance_s.view_mut((0, 0), (total_elements, total_elements));

        // Compute projected prior covariance -> H * P (M x D)
        InPlaceGemm::gemm(&mut hp_active, 1.0, &h_active, &model.p, 0.0);

        // Assemble innovation covariance -> S = (H * P) * H^T + R (M x M)
        s_active.copy_from(&r_active);
        InPlaceGemm::gemm_bt_sym(&mut s_active, 1.0, &hp_active, &h_active, 1.0);

        // Factorize S = L * U in-place for gain system solve
        ws.lu_obs_scratch
            .view_mut((0, 0), (total_elements, total_elements))
            .copy_from(&s_active);
        InPlaceLUP::factorize(&mut ws.lu_obs_scratch, &mut ws.lu_pivots, total_elements)?;

        // Solve S * K^T = (H * P_prior) in-place and transpose into `ws.scratch_k` (D x M)
        InPlaceLUP::solve_matrix(&ws.lu_obs_scratch, &mut ws.lu_pivots, total_elements, &mut hp_active);
        let mut k_active = ws.scratch_k.view_mut((0, 0), (state_dim, total_elements));
        hp_active.transpose_to(&mut k_active);

        // Update posterior state mean -> x_post = x_prior + K * y
        model.x.gemv(1.0, &k_active, &ws.scratch_y.rows(0, total_elements), 1.0);

        // Form Joseph factor A = I_D - K * H
        ws.k_times_h_scratch.fill_with_identity();
        InPlaceGemm::gemm(&mut ws.k_times_h_scratch, -1.0, &k_active, &h_active, 1.0);

        // Compute quadratic prior term -> (A * P) * A^T
        InPlaceGemm::gemm(&mut ws.state_dim_scratch, 1.0, &ws.k_times_h_scratch, &model.p, 0.0);
        InPlaceGemm::gemm_bt_sym(&mut model.p, 1.0, &ws.state_dim_scratch, &ws.k_times_h_scratch, 0.0);

        // Add quadratic sensor noise term -> P_post += (K * R) * K^T
        let mut k_r_active = ws.p_times_ht_prior.view_mut((0, 0), (state_dim, total_elements));
        InPlaceGemm::gemm(&mut k_r_active, 1.0, &k_active, &r_active, 0.0);
        InPlaceGemm::gemm_bt_sym(&mut model.p, 1.0, &k_r_active, &k_active, 1.0);

        model.enforce_covariance_symmetry();
        Ok(())
    }

    /// Solves a local spatial weighted least-squares regression into the workspace state buffer.
    pub fn estimate_state_via_wls<SM, OM>(
        system: &SM,
        sensor: &OM,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        obs_layer: usize,
    ) -> Result<(), FilterError>
    where
        SM: SystemModel, 
        OM: ObservationModel<System = SM>
    {
        let n_spatial = system.observable_spatial_dimension();
        let obs_offset = obs_layer * n_spatial;

        if obs_offset + n_spatial > ws.scratch_h.ncols() {
            return Err(FilterError::DimensionMismatch);
        }

        if !aperture.verify_rank_conditioning(obs_window, n_spatial) {
            return Err(FilterError::DimensionMismatch);
        }

        let active_dim = aperture.element_count(obs_window);
        let full_dim = obs_window.measurements.len();

        ws.matrix_a.view_mut((0, 0), (n_spatial, n_spatial)).fill(0.0);
        ws.vector_b.rows_mut(0, n_spatial).fill(0.0);

        let h_full_view = ws.scratch_h.view((0, 0), (full_dim, ws.scratch_h.ncols()));
        let r_full_view = ws.scratch_r.view((0, 0), (full_dim, full_dim));

        if sensor.is_independent() {
            // Slice the sensor's observed layer block (0..n_spatial or n_spatial..2*n_spatial)
            let h_spatial_columns = h_full_view.columns(obs_offset, n_spatial);

            for logical_i in 0..active_dim {
                let i = aperture.map_index(logical_i, obs_window);
                if !obs_window.valid_mask[i] || r_full_view[(i, i)] <= 1e-9 { 
                    continue;
                }

                let w_i = 1.0 / r_full_view[(i, i)];
                let z_i = obs_window.measurements[i];

                let mut normal_matrix_view = ws.matrix_a.view_mut((0, 0), (n_spatial, n_spatial));
                let mut normal_vector_view = ws.vector_b.rows_mut(0, n_spatial);

                for col in 0..n_spatial {
                    let h_col = h_spatial_columns[(i, col)];
                    let w_h_col = w_i * h_col;
                    normal_vector_view[col] += w_h_col * z_i;

                    for row in 0..n_spatial {
                        normal_matrix_view[(row, col)] += w_h_col * h_spatial_columns[(i, row)];
                    }
                }
            }
        } else {
            let mut r_sub = ws.lu_obs_scratch.view_mut((0, 0), (active_dim, active_dim));
            let mut h_solved_container = ws.innovation_covariance_s.view_mut((0, 0), (active_dim, n_spatial));
            let mut measurements_container = ws.transient_obs_scratch.rows_mut(0, active_dim);

            for r_loc in 0..active_dim {
                let r_glob = aperture.map_index(r_loc, obs_window);
                measurements_container[r_loc] = obs_window.measurements[r_glob];
                for s in 0..n_spatial {
                    h_solved_container[(r_loc, s)] = h_full_view[(r_glob, obs_offset + s)];
                }
                for c_loc in 0..active_dim {
                    let c_glob = aperture.map_index(c_loc, obs_window);
                    r_sub[(r_loc, c_loc)] = r_full_view[(r_glob, c_glob)];
                }
            }

            for r_loc in 0..active_dim {
                for s in 0..n_spatial {
                    ws.p_times_ht_prior[(s, r_loc)] = h_solved_container[(r_loc, s)];
                }
            }

            InPlaceLUP::factorize(&mut ws.lu_obs_scratch, &mut ws.lu_pivots, active_dim)?;
            InPlaceLUP::solve_matrix(&ws.lu_obs_scratch, &mut ws.lu_pivots, active_dim, &mut h_solved_container);

            let ht_spatial_view = ws.p_times_ht_prior.view((0, 0), (n_spatial, active_dim));
            let mut normal_matrix_view = ws.matrix_a.view_mut((0, 0), (n_spatial, n_spatial));
            InPlaceGemm::gemm(&mut normal_matrix_view, 1.0, &ht_spatial_view, &h_solved_container, 0.0);

            InPlaceLUP::solve_vector(&ws.lu_obs_scratch, &mut ws.lu_pivots, active_dim, &mut measurements_container);

            let mut normal_vector_view = ws.vector_b.rows_mut(0, n_spatial);
            normal_vector_view.gemv(1.0, &ht_spatial_view, &measurements_container, 0.0);
        }

        ws.lu_state_scratch.view_mut((0, 0), (n_spatial, n_spatial))
            .copy_from(&ws.matrix_a.view((0, 0), (n_spatial, n_spatial)));

        InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial)?;
        
        let mut final_coefficients = ws.scratch_x.rows_mut(0, n_spatial);
        final_coefficients.copy_from(&ws.vector_b.rows(0, n_spatial));
        
        InPlaceLUP::solve_vector(&ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial, &mut final_coefficients);

        Ok(())
    }

    /// Initializes a cell's spatial state vector and diagonal covariance using weighted least squares.
    pub fn initialize_state_via_wls<SM, OM>(
        model: &mut LightweightStateModel,
        system: &SM,
        sensor: &OM,
        obs_window: &DualApertureWindow,
        core_window: &mut DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace,
        init_p_diag: f32,
    ) -> Result<(), FilterError>
    where
        SM: SystemModel, 
        OM: ObservationModel<System = SM>
    {
        let n_spatial = system.observable_spatial_dimension();

        if obs_window.measurements.len() <= ws.scratch_h.nrows() {
            let total_elements = obs_window.measurements.len();
            sensor.measurement_matrix(
                system,
                &obs_window.coord_x,
                &obs_window.coord_y,
                &mut ws.scratch_h,
                total_elements,
            );
            sensor.measurement_covariance(
                &obs_window.grad_x,
                &obs_window.grad_y,
                &obs_window.coord_x,
                &obs_window.coord_y,
                &obs_window.valid_mask,
                &mut ws.scratch_r,
                model_ws,
                total_elements,
            );
            Self::estimate_state_via_wls(system, sensor, obs_window, aperture, ws, 0)?;
        } else {
            // `obs_window` is outer-sized while `ws` is inner-sized: pack active elements into `core_window`
            let count = core_window.gather_inner_core(obs_window).min(ws.scratch_h.nrows());
            sensor.measurement_matrix(
                system,
                &core_window.coord_x,
                &core_window.coord_y,
                &mut ws.scratch_h,
                count,
            );
            sensor.measurement_covariance(
                &core_window.grad_x,
                &core_window.grad_y,
                &core_window.coord_x,
                &core_window.coord_y,
                &core_window.valid_mask,
                &mut ws.scratch_r,
                model_ws,
                count,
            );
            Self::estimate_state_via_wls(system, sensor, core_window, ApertureMode::Inner, ws, 0)?;
        }

        model.x.fill(0.0);
        for i in 0..n_spatial {
            model.x[i] = ws.scratch_x[i];
        }

        // Prevent covariance locking using the master configuration scale
        model.p.fill_with_identity();
        model.p *= init_p_diag as f64;

        system.clear_prior_diagonals(model);

        Ok(())
    }

    /// Propagates the state vector and error covariance matrix forward across time step dt.
    #[inline]
    pub fn predict<SM>(
        model: &mut LightweightStateModel,
        system: &SM,
        ws: &mut FilterWorkspace,
        q_poly: f64,
        q_velocity:f64,
        r_inner: f64,
        r_outer: f64,
        dt: f64,
    ) -> Result<(), FilterError>
    where
        SM: SystemModel,
    {
        let state_len = model.x.len();
        if ws.transition_matrix.nrows() < state_len
            || ws.transition_matrix.ncols() < state_len
            || ws.p_updated.nrows() < state_len
            || ws.p_updated.ncols() < state_len
        {
            return Err(FilterError::DimensionMismatch);
        }

        system.seed_uninitialized_prior(model, r_inner, r_outer, dt);

        // Populate state transition operator F(dt) and process noise covariance Q(dt)
        system.populate_transition_matrix(dt, &mut ws.transition_matrix)?;
        system.populate_process_noise(&model.x, r_inner, dt, q_poly, q_velocity, &mut ws.p_updated)?;

        // Propagate state mean: x_{k|k-1} = F * x_{k-1|k-1}
        ws.scratch_x.gemv(1.0, &ws.transition_matrix, &model.x, 0.0);
        model.x.copy_from(&ws.scratch_x);

        // Propagate state covariance: P_{k|k-1} = (F * P_{k-1|k-1}) * F^T + Q
        InPlaceGemm::gemm(&mut ws.state_dim_scratch, 1.0, &ws.transition_matrix, &model.p, 0.0);
        InPlaceGemm::gemm_bt_sym(&mut model.p, 1.0, &ws.state_dim_scratch, &ws.transition_matrix, 0.0);
        model.p += &ws.p_updated;

        // model.enforce_covariance_symmetry(); // enforced by gemm_bt_sym
        Ok(())
    }

    /// Executes a single-pass linear Kalman measurement update and records diagnostic telemetry.
    #[inline]
    pub fn update<SM, OM>(
        model: &mut LightweightStateModel,
        system: &SM,
        sensor: &OM,
        policy: &EstimationPolicy,
        obs_window: &DualApertureWindow,
        core_window: &mut DualApertureWindow,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace,
    ) -> Result<TelemetryRecord, FilterError>
    where
        SM: SystemModel, 
        OM: ObservationModel<System = SM>
    {
        // Set Inner ApertureMode for standard linear updates
        let aperture = ApertureMode::Inner;
        let total_elements = core_window.gather_inner_core(obs_window);
        let active_obs = &*core_window;
        let n_spatial = system.observable_spatial_dimension();
        const LM_LAMBDA: f64 = 0.0;

        // Verify rank condition
        if !aperture.verify_rank_conditioning(active_obs, n_spatial) {
            return Ok(Self::handle_catastrophic_recovery_fallback(
                model, system, sensor, policy, active_obs, aperture, ws, f64::INFINITY
            ));
        }

        // Build base layout matrices
        sensor.measurement_matrix(system, &active_obs.coord_x, &active_obs.coord_y, &mut ws.scratch_h, total_elements);
        sensor.measurement_covariance(&active_obs.grad_x, &active_obs.grad_y, &active_obs.coord_x, &active_obs.coord_y, &active_obs.valid_mask, &mut ws.scratch_r, model_ws, total_elements);

        ws.p_prior_cache.copy_from(&model.p);

        let obs_layer = sensor.observed_layer();
        let obs_offset = obs_layer * n_spatial;

        // Compute a priori innovation residual: y = z - H * x_prior
        {
            let h_active = ws.scratch_h.view((0, 0), (total_elements, ws.scratch_h.ncols()));
            let mut prior_inn_active = ws.prior_innovation.rows_mut(0, total_elements);
            prior_inn_active.copy_from(&active_obs.measurements.rows(0, total_elements));
            prior_inn_active.gemv(-1.0, &h_active, &model.x, 1.0);
        }

        // Allow phase-based sensors to unwrap 2*PI cycle ambiguities after subtracting H * x_prior
        sensor.post_process_innovation(&active_obs.valid_mask, &mut ws.prior_innovation, total_elements);
        Self::zero_vector_elements_by_mask(&active_obs.valid_mask, &mut ws.prior_innovation, active_obs, aperture);

        {
            ws.scratch_y
                .rows_mut(0, total_elements)
                .copy_from(&ws.prior_innovation.rows(0, total_elements));
        }

        Self::zero_matrix_rows_by_mask(&active_obs.valid_mask, &mut ws.scratch_h, active_obs, aperture);
        if !sensor.is_independent() {
            Self::mask_covariance_rows(&active_obs.valid_mask, &mut ws.scratch_r, total_elements);
        }

        let (alpha, discrepancy_index) = Self::calculate_fading_alpha(
            model, system, sensor, policy, active_obs, aperture, ws, 0.0, 0.0
        );
        if alpha <= 0.0 {
            return Ok(Self::handle_catastrophic_recovery_fallback(
                model, system, sensor, policy, active_obs, aperture, ws, discrepancy_index
            ));
        }

        let total_dim = system.total_state_dimension();
        let nis = Self::evaluate_telemetry_nis_bounded(
            total_dim, n_spatial, active_obs, ApertureMode::Inner, sensor.is_independent(), ws
        ) as f32;

        // Cache uninflated prior mean after `calculate_fading_alpha` (which borrows `ws.alpha_delta_view`).
        ws.alpha_delta_view.copy_from(&model.x);

        if policy.robust {
            RobustEstimationEngine::inflate_measurement_noise(
                &ws.scratch_y, &mut ws.scratch_r, &active_obs.valid_mask, policy, &mut ws.transient_obs_scratch, total_elements
            );
        }

        Self::apply_fading_factor(model, ws, alpha, n_spatial, obs_layer, false);

        let state_dim = model.x.len();
        if sensor.is_independent() && state_dim < active_obs.valid_count_core {
            if let Err(FilterError::SingularMatrix) =
                Self::execute_woodbury_update(model, ws, 1e-9, total_elements, LM_LAMBDA)
            {
                Self::execute_joseph_update(model, ws, total_elements)?;
            }
        } else {
            Self::execute_joseph_update(model, ws, total_elements)?;
        }

        Ok(TelemetryRecord {
            nis,
            d_kl: Self::evaluate_telemetry_d_kl(&model.x, &model.p, obs_offset, n_spatial, total_dim, ws) as f32,
            rmse: Self::evaluate_telemetry_rmse_bounded(&model.x, active_obs, ApertureMode::Inner, ws) as f32,
            alpha: alpha as f32,
            state_discrepancy: discrepancy_index as f32,
            valid_obs_count: active_obs.valid_count_core.min(u16::MAX as usize) as u16,
            iekf_iterations: 0,
        })
    }

    /// Re-evaluates measurement noise, masks invalid entries, and updates residuals at the current iterate.
    #[inline(always)]
    fn synchronize_iteration<OM>(
        sensor: &OM,
        policy: &EstimationPolicy,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace, 
    ) where
        OM: ObservationModel,
    {
        let total_elements = aperture.element_count(obs_window);

        sensor.measurement_covariance(
            &obs_window.grad_x, 
            &obs_window.grad_y, 
            &obs_window.coord_x, 
            &obs_window.coord_y, 
            &obs_window.valid_mask, 
            &mut ws.scratch_r, 
            model_ws,
            total_elements,
        );

        if policy.robust {
            RobustEstimationEngine::inflate_measurement_noise(
                &ws.scratch_y, 
                &mut ws.scratch_r, 
                &obs_window.valid_mask, 
                &policy, 
                &mut ws.transient_obs_scratch,
                total_elements,
            );
        }

        Self::zero_matrix_rows_by_mask(&obs_window.valid_mask, &mut ws.scratch_h, obs_window, aperture);
        Self::zero_vector_elements_by_mask(&obs_window.valid_mask, &mut ws.scratch_y, obs_window, aperture);
        if !sensor.is_independent() {
            Self::mask_covariance_rows(&obs_window.valid_mask, &mut ws.scratch_r, total_elements);
        }
    }

    /// Runs the iterative Gauss-Newton alignment loop for non-linear observation updates.
    #[inline(always)]
    fn execute_iekf_optimization<NL, OM>(
        model: &mut LightweightStateModel,
        system: &NL,
        sensor: &OM,
        policy: &EstimationPolicy,
        nl_policy: &NonLinearPolicy, 
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace,
        dt: f64,
    ) -> Result<usize, FilterError>
    where
        NL: NonLinearPhysicsModel, 
        OM: ObservationModel<System = NL>
    {
        let mut converged = false;
        let mut iter = 0;
        let mut step_norm: f64;
        let total_elements = aperture.element_count(obs_window);

        while !converged && iter < nl_policy.max_iterations {
            system.evaluate_observation_physics(model, obs_window, aperture, ws, dt)?;
            Self::synchronize_iteration(sensor, policy, obs_window, aperture, ws, model_ws);

            let state_dim = model.x.len();
            if sensor.is_independent() && state_dim < obs_window.valid_count {
                ws.delta_x.copy_from(&ws.alpha_x_eulerian);
                ws.delta_x -= &model.x;
                ws.scratch_y.gemv(-1.0, &ws.scratch_h, &ws.delta_x, 1.0);

                if iter > 0 {
                    model.p.copy_from(&ws.p_updated);
                }

                ws.delta_x.copy_from(&model.x);
                model.x.copy_from(&ws.alpha_x_eulerian);

                match Self::execute_woodbury_update(
                    model, ws, 1e-9, total_elements, nl_policy.lm_lambda
                ) {
                    Ok(()) => {
                        ws.delta_x -= &model.x;
                        step_norm = ws.delta_x.norm();
                    }
                    Err(FilterError::SingularMatrix) => {
                        model.x.copy_from(&ws.delta_x);
                        ws.active_r_scratch
                            .view_mut((0, 0), (total_elements, total_elements))
                            .copy_from(&ws.scratch_r.view((0, 0), (total_elements, total_elements)));
                        step_norm = Self::execute_lm_gauss_newton(&model.x, &model.p, ws, nl_policy, total_elements)?;
                        model.x.copy_from(&ws.vector_b);
                    }
                    Err(e) => return Err(e),
                }
                if step_norm < nl_policy.epsilon { converged = true; }
            } else {
                ws.active_r_scratch
                    .view_mut((0, 0), (total_elements, total_elements))
                    .copy_from(&ws.scratch_r.view((0, 0), (total_elements, total_elements)));
                step_norm = Self::execute_lm_gauss_newton(&model.x, &model.p, ws, nl_policy, total_elements)?;
                model.x.copy_from(&ws.vector_b);
                if step_norm < nl_policy.epsilon { converged = true; }
            }
            iter += 1;
        }

        let state_dim = model.x.len();
        if sensor.is_independent() && state_dim < obs_window.valid_count_core {
            // Form Joseph factor A = I_D - K * H
            ws.k_times_h_scratch.fill_with_identity();
            InPlaceGemm::gemm(&mut ws.k_times_h_scratch, -1.0, &ws.scratch_k, &ws.scratch_h, 1.0);

            // Compute quadratic prior term -> (A * P_prior) * A^T
            InPlaceGemm::gemm(&mut ws.state_dim_scratch, 1.0, &ws.k_times_h_scratch, &model.p, 0.0);
            InPlaceGemm::gemm_bt_sym(&mut ws.p_updated, 1.0, &ws.state_dim_scratch, &ws.k_times_h_scratch, 0.0);

            // Add quadratic sensor noise term -> P_updated += (K * R) * K^T
            InPlaceGemm::gemm(&mut ws.p_times_ht_prior, 1.0, &ws.scratch_k, &ws.scratch_r, 0.0);
            InPlaceGemm::gemm_bt_sym(&mut ws.p_updated, 1.0, &ws.p_times_ht_prior, &ws.scratch_k, 1.0);

            model.p.copy_from(&ws.p_updated);
        }

        Ok(iter)
    }

    /// Computes a single Levenberg-Marquardt damped Gauss-Newton step in observation space.
    #[inline]
    fn execute_lm_gauss_newton(
        current_x: &DVector<f64>,
        prior_p: &DMatrix<f64>,
        ws: &mut FilterWorkspace,
        nl_policy: &NonLinearPolicy,
        active_elements: usize,
    ) -> Result<f64, FilterError> {
        let state_dim = current_x.len();
        let h_active = ws.scratch_h.view((0, 0), (active_elements, state_dim));
        let r_active = ws.active_r_scratch.view((0, 0), (active_elements, active_elements));
        let mut hp_active = ws.h_times_p_prior.view_mut((0, 0), (active_elements, state_dim));
        let mut s_active = ws.innovation_covariance_s.view_mut((0, 0), (active_elements, active_elements));

        // Compute projected prior covariance -> H * P_prior (M_s x D)
        InPlaceGemm::gemm(&mut hp_active, 1.0, &h_active, prior_p, 0.0);

        // Assemble innovation covariance -> S = (H * P_prior) * H^T + R (M_s x M_s)
        s_active.copy_from(&r_active);
        InPlaceGemm::gemm_bt_sym(&mut s_active, 1.0, &hp_active, &h_active, 1.0);

        // Optional Levenberg-Marquardt diagonal damping: S_reg = S + lambda * I_{M_s}
        if nl_policy.lm_lambda > 0.0 {
            for i in 0..active_elements {
                s_active[(i, i)] += nl_policy.lm_lambda;
            }
        }

        // Factorize S_reg = L * U
        ws.lu_obs_scratch
            .view_mut((0, 0), (active_elements, active_elements))
            .copy_from(&s_active);
        InPlaceLUP::factorize(&mut ws.lu_obs_scratch, &mut ws.lu_pivots, active_elements)?;

        // Solve S_reg * K^T = (H * P_prior) in-place and transpose into `ws.scratch_k` (D x M_s)
        InPlaceLUP::solve_matrix(&ws.lu_obs_scratch, &mut ws.lu_pivots, active_elements, &mut hp_active);
        let mut k_active = ws.scratch_k.view_mut((0, 0), (state_dim, active_elements));
        hp_active.transpose_to(&mut k_active);

        // Re-center residual around prior anchor x_0 -> y_centered = y - H * (x_0 - x_iter)
        ws.delta_x.copy_from(&ws.alpha_x_eulerian);
        ws.delta_x -= current_x;
        let mut y_active = ws.scratch_y.rows_mut(0, active_elements);
        y_active.gemv(-1.0, &h_active, &ws.delta_x, 1.0);

        // Compute next Gauss-Newton iterate -> x_{next} = x_0 + K * y_centered
        ws.vector_b.copy_from(&ws.alpha_x_eulerian);
        ws.vector_b.gemv(1.0, &k_active, &y_active, 1.0);

        ws.delta_x.copy_from(&ws.vector_b);
        ws.delta_x -= current_x;
        Ok(ws.delta_x.norm())
    }

    /// Executes an Iterated Extended Kalman Filter (IEKF) update for non-linear observation physics.
    pub fn update_nonlinear<NL, OM>(
        model: &mut LightweightStateModel,
        system: &NL,
        sensor: &OM,
        policy: &EstimationPolicy,
        nl_policy: &NonLinearPolicy,
        obs_window: &DualApertureWindow,
        core_window: &mut DualApertureWindow,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace,
        dt: f64,
    ) -> Result<TelemetryRecord, FilterError>
    where
        NL: NonLinearPhysicsModel,
        OM: ObservationModel<System = NL>,
    {
        let aperture = ApertureMode::Inner;
        let total_elements = core_window.gather_inner_core(obs_window);
        let active_obs = &*core_window;
        let n_spatial = system.observable_spatial_dimension();

        if !aperture.verify_rank_conditioning(active_obs, n_spatial) {
            return Ok(Self::handle_catastrophic_recovery_fallback(
                model, system, sensor, policy, active_obs, aperture, ws, f64::INFINITY
            ));
        }

        // Evaluate true non-linear observation physics h(x_prior) and Jacobian H_nl into `ws.scratch_y` and `ws.scratch_h` first.
        system.evaluate_observation_physics(model, active_obs, aperture, ws, dt)?;

        // Mask invalid elements in `ws.scratch_y` and preserve the true non-linear innovation in `ws.prior_innovation`.
        Self::zero_vector_elements_by_mask(&active_obs.valid_mask, &mut ws.scratch_y, active_obs, aperture);
        ws.prior_innovation.copy_from(&ws.scratch_y);

        // Park H_nl in idle `ws.h_times_p_prior` via O(1) zero-allocation pointer swap, then build linear Eulerian H in `ws.scratch_h` for alpha WLS.
        std::mem::swap(&mut ws.scratch_h, &mut ws.h_times_p_prior);
        sensor.measurement_matrix(system, &active_obs.coord_x, &active_obs.coord_y, &mut ws.scratch_h, total_elements);
        sensor.measurement_covariance(
            &active_obs.grad_x,
            &active_obs.grad_y,
            &active_obs.coord_x,
            &active_obs.coord_y,
            &active_obs.valid_mask,
            &mut ws.scratch_r,
            model_ws,
            total_elements,
        );
        Self::zero_matrix_rows_by_mask(&active_obs.valid_mask, &mut ws.scratch_h, active_obs, aperture);
        if !sensor.is_independent() {
            Self::mask_covariance_rows(&active_obs.valid_mask, &mut ws.scratch_r, total_elements);
        }
        ws.p_prior_cache.copy_from(&model.p);

        let (alpha, discrepancy_index) = Self::calculate_fading_alpha(
            model, system, sensor, policy, active_obs, aperture, ws,  0.0, dt
        );
        std::mem::swap(&mut ws.scratch_h, &mut ws.h_times_p_prior);

        if alpha <= 0.0 {
            return Ok(Self::handle_catastrophic_recovery_fallback(
                model, system, sensor, policy, active_obs, aperture, ws, discrepancy_index
            ));
        }

        // Compute prior NIS on uninflated sensor noise while ws.scratch_h holds H_nl
        let total_dim = system.total_state_dimension();
        let nis = Self::evaluate_telemetry_nis_bounded(total_dim, n_spatial, active_obs, ApertureMode::Inner, sensor.is_independent(), ws) as f32;

        Self::apply_fading_factor(model, ws, alpha, n_spatial, 0, false);

        // Unwind prior mean into Eulerian (0, 0) frame so `x_prior` matches post-update Eulerian `model.x`
        system.lagrangian_to_eulerian(model, ws, dt)?;
        ws.alpha_delta_view.copy_from(&ws.alpha_x_eulerian);

        // Cache inflated P_prior in ws.p_updated and prior mean anchor x_0 in ws.alpha_x_eulerian
        ws.p_updated.copy_from(&model.p);
        ws.alpha_x_eulerian.copy_from(&model.x);

        let iters_executed = Self::execute_iekf_optimization(
            model, system, sensor, policy, nl_policy, active_obs, aperture, ws, model_ws, dt
        )?;

        // Re-center posterior Lagrangian estimate onto the globally fixed (0, 0) Eulerian cell origin
        system.lagrangian_to_eulerian(model, ws, dt)?;
        model.x.copy_from(&ws.alpha_x_eulerian);
        model.p.copy_from(&ws.alpha_p_eulerian);
        model.enforce_covariance_symmetry();

        // Build masked linear Eulerian H at (coord_x, coord_y) so posterior RMSE is evaluated directly
        // against the re-centered Eulerian surface and ws.scratch_h stays masked
        sensor.measurement_matrix(system, &active_obs.coord_x, &active_obs.coord_y, &mut ws.scratch_h, total_elements);
        Self::zero_matrix_rows_by_mask(&active_obs.valid_mask, &mut ws.scratch_h, active_obs, aperture);

        let d_kl = Self::evaluate_telemetry_d_kl(
            &model.x, &model.p, 0, n_spatial, total_dim, ws,
        ) as f32;
        let rmse = Self::evaluate_telemetry_rmse_bounded(
            &model.x, active_obs, ApertureMode::Inner, ws
        ) as f32;

        Ok(TelemetryRecord {
            nis,
            d_kl,
            rmse,
            alpha: alpha as f32,
            state_discrepancy: discrepancy_index as f32,
            valid_obs_count: active_obs.valid_count_core.min(u16::MAX as usize) as u16,
            iekf_iterations: iters_executed as u16,
        })
    }

    /// Evaluates back-projected residual `res = z_i - phi(x_i - vx*dt, y_i - vy*dt)^T beta`
    /// and Huber-weighted precision `w_i` at `(xi, yi)`.
    #[inline(always)]
    fn evaluate_shifted_pixel(
        model_x: &DVector<f64>,
        schema: &SurfaceModelSchema,
        policy: &EstimationPolicy,
        n_spatial: usize,
        z_obs: f64,
        inv_r: f64,
        inv_sigma: f64,
        xi: f64,
        yi: f64,
    ) -> (f64, f64, f64) {
        let x = model_x.as_slice();
        let h_pred = match n_spatial {
            6 => {
                // P = 2 Cantor order: [1, x, y, x^2, xy, y^2]
                let x2 = xi * xi;
                let y2 = yi * yi;
                x[0] + x[1] * xi + x[2] * yi + x[3] * x2 + x[4] * xi * yi + x[5] * y2
            }
            10 => {
                // P = 3 Cantor order: [1, x, y, x^2, xy, y^2, x^3, x^2y, xy^2, y^3]
                let x2 = xi * xi;
                let y2 = yi * yi;
                x[0]
                    + x[1] * xi
                    + x[2] * yi
                    + x[3] * x2
                    + x[4] * xi * yi
                    + x[5] * y2
                    + x[6] * x2 * xi
                    + x[7] * x2 * yi
                    + x[8] * xi * y2
                    + x[9] * y2 * yi
            }
            _ => {
                let mut acc = 0.0;
                for j in 0..n_spatial {
                    acc += x[j] * schema.calculate_basis_coefficient(j, xi, yi);
                }
                acc
            }
        };

        let res = z_obs - h_pred;
        let v_prime = res.abs() * inv_sigma;
        let (loss, weight) = if policy.robust && v_prime > policy.k0 {
            (2.0 * policy.k0 * (v_prime - 0.5 * policy.k0), inv_r * (policy.k0 / v_prime))
        } else {
            (v_prime * v_prime, inv_r)
        };
        (res, loss, weight)
    }

    /// Register-unrolled analytical surface gradients `(gx, gy)` at `(xi, yi)`
    /// for `P = 2` and `P = 3`, falling back to schema for `P >= 4`.
    #[inline(always)]
    fn evaluate_shifted_gradients(
        model_x: &DVector<f64>,
        schema: &SurfaceModelSchema,
        n_spatial: usize,
        xi: f64,
        yi: f64,
    ) -> (f64, f64) {
        let x = model_x.as_slice();
        match n_spatial {
            6 => {
                let gx = x[1] + 2.0 * x[3] * xi + x[4] * yi;
                let gy = x[2] + x[4] * xi + 2.0 * x[5] * yi;
                (gx, gy)
            }
            10 => {
                let x2 = xi * xi;
                let y2 = yi * yi;
                let xy = xi * yi;
                let gx = x[1] + 2.0 * x[3] * xi + x[4] * yi + 3.0 * x[6] * x2 + 2.0 * x[7] * xy + x[8] * y2;
                let gy = x[2] + x[4] * xi + 2.0 * x[5] * yi + x[7] * x2 + 2.0 * x[8] * xy + 3.0 * x[9] * y2;
                (gx, gy)
            }
            _ => (
                schema.evaluate_analytical_gradient_x(model_x, xi, yi),
                schema.evaluate_analytical_gradient_y(model_x, xi, yi),
            ),
        }
    }

    /// Executes the Joseph-stabilized dense Kalman update for spatially correlated (SOAR) sensors.
    #[inline]
    fn apply_joseph_dense_update(
        model: &mut LightweightStateModel,
        ws: &mut FilterWorkspace,
        nl_policy: &NonLinearPolicy,
        active_elements: usize,
    ) -> Result<(), FilterError> {
        let state_dim = model.x.len();
        ws.alpha_x_eulerian.copy_from(&model.x);

        let _ = Self::execute_lm_gauss_newton(&model.x, &model.p, ws, nl_policy, active_elements)?;
        model.x.copy_from(&ws.vector_b);

        let h_active = ws.scratch_h.view((0, 0), (active_elements, state_dim));
        let r_active = ws.active_r_scratch.view((0, 0), (active_elements, active_elements));
        let k_active = ws.scratch_k.view((0, 0), (state_dim, active_elements));

        ws.k_times_h_scratch.fill_with_identity();
        InPlaceGemm::gemm(&mut ws.k_times_h_scratch, -1.0, &k_active, &h_active, 1.0);
        InPlaceGemm::gemm(&mut ws.state_dim_scratch, 1.0, &ws.k_times_h_scratch, &model.p, 0.0);
        InPlaceGemm::gemm_bt_sym(&mut ws.p_updated, 1.0, &ws.state_dim_scratch, &ws.k_times_h_scratch, 0.0);

        let mut k_r_active = ws.p_times_ht_prior.view_mut((0, 0), (state_dim, active_elements));
        InPlaceGemm::gemm(&mut k_r_active, 1.0, &k_active, &r_active, 0.0);
        InPlaceGemm::gemm_bt_sym(&mut ws.p_updated, 1.0, &k_r_active, &k_active, 1.0);
        model.p.copy_from(&ws.p_updated);
        Ok(())
    }

    /// Evaluates normalized Huber/quadratic data residual loss over the shifted
    /// inner core disk `W_s(v)` plus the prior velocity Mahalanobis penalty.
    #[inline(always)]
    fn evaluate_alignment_objective(
        ctx: &AlignmentContext<'_>,
        vx_cand: f64,
        vy_cand: f64,
    ) -> (f64, usize) {
        let r_inner = ctx.obs_window.inner_radius;
        let r_inner_sq = r_inner * r_inner;
        let use_moving_core = r_inner > 0.0;

        let cx = ctx.obs_window.coord_x.as_slice();
        let cy = ctx.obs_window.coord_y.as_slice();
        let gx_obs = ctx.obs_window.grad_x.as_slice();
        let gy_obs = ctx.obs_window.grad_y.as_slice();
        let meas = ctx.obs_window.measurements.as_slice();
        let mask = ctx.obs_window.valid_mask.as_slice();

        let mut loss_sum = 0.0;
        let mut count = 0usize;

        for i in 0..ctx.total_elements {
            if !mask[i] {
                continue;
            }
            let r_ii = ctx.sz_sq + ctx.sx_sq * gx_obs[i] * gx_obs[i] + ctx.sy_sq * gy_obs[i] * gy_obs[i];
            if r_ii <= 1e-12 {
                continue;
            }
            let xi = cx[i] - vx_cand * ctx.dt;
            let yi = cy[i] - vy_cand * ctx.dt;
            if use_moving_core && (xi * xi + yi * yi) > r_inner_sq {
                continue;
            }

            let inv_r = 1.0 / r_ii;
            let (_, loss, _) = Self::evaluate_shifted_pixel(
                ctx.model_x,
                ctx.schema,
                ctx.policy,
                ctx.n_spatial,
                meas[i],
                inv_r,
                inv_r.sqrt(),
                xi,
                yi,
            );
            loss_sum += loss;
            count += 1;
        }

        if count < ctx.min_core_hits {
            return (f64::INFINITY, count);
        }

        let dvx = vx_cand - ctx.vx_prior;
        let dvy = vy_cand - ctx.vy_prior;
        let prior_cost =
            ctx.inv_pv_xx * dvx * dvx + 2.0 * ctx.inv_pv_xy * dvx * dvy + ctx.inv_pv_yy * dvy * dvy;

        (loss_sum / (count as f64) + prior_cost, count)
    }

    /// Refines a candidate velocity basin `(start_vx, start_vy)` using 2x2 Levenberg-Marquardt
    /// damped Gauss-Newton iterations with Armijo step-halving backtracking.
    #[inline(always)]
    fn refine_velocity_basin(
        ctx: &AlignmentContext<'_>,
        start_cost: f64,
        start_vx: f64,
        start_vy: f64,
    ) -> (f64, f64, f64, usize) {
        if !start_cost.is_finite() {
            return (f64::INFINITY, start_vx, start_vy, 0);
        }

        let r_inner = ctx.obs_window.inner_radius;
        let r_inner_sq = r_inner * r_inner;
        let use_moving_core = r_inner > 0.0;

        let cx = ctx.obs_window.coord_x.as_slice();
        let cy = ctx.obs_window.coord_y.as_slice();
        let gx_obs = ctx.obs_window.grad_x.as_slice();
        let gy_obs = ctx.obs_window.grad_y.as_slice();
        let meas = ctx.obs_window.measurements.as_slice();
        let mask = ctx.obs_window.valid_mask.as_slice();

        let mut local_cost = start_cost;
        let mut vx_iter = start_vx;
        let mut vy_iter = start_vy;
        let mut iters_executed = 0usize;

        'refine: for _ in 0..ctx.nl_policy.max_iterations {
            iters_executed += 1;
            let mut a00 = ctx.nl_policy.lm_lambda;
            let mut a01 = 0.0;
            let mut a11 = ctx.nl_policy.lm_lambda;
            let mut b0 = 0.0;
            let mut b1 = 0.0;
            let mut core_hits = 0usize;

            for i in 0..ctx.total_elements {
                if !mask[i] {
                    continue;
                }
                let r_ii = ctx.sz_sq + ctx.sx_sq * gx_obs[i] * gx_obs[i] + ctx.sy_sq * gy_obs[i] * gy_obs[i];
                if r_ii <= 1e-12 {
                    continue;
                }
                let xi = cx[i] - vx_iter * ctx.dt;
                let yi = cy[i] - vy_iter * ctx.dt;
                if use_moving_core && (xi * xi + yi * yi) > r_inner_sq {
                    continue;
                }
                core_hits += 1;

                let inv_r = 1.0 / r_ii;
                let (res, _, w) = Self::evaluate_shifted_pixel(
                    ctx.model_x,
                    ctx.schema,
                    ctx.policy,
                    ctx.n_spatial,
                    meas[i],
                    inv_r,
                    inv_r.sqrt(),
                    xi,
                    yi,
                );
                let (gx, gy) =
                    Self::evaluate_shifted_gradients(ctx.model_x, ctx.schema, ctx.n_spatial, xi, yi);
                let hx = -ctx.dt * gx;
                let hy = -ctx.dt * gy;

                a00 += w * hx * hx;
                a01 += w * hx * hy;
                a11 += w * hy * hy;
                b0 += w * hx * res;
                b1 += w * hy * res;
            }

            if core_hits < ctx.min_core_hits {
                break;
            }
            let det_a = a00 * a11 - a01 * a01;
            if det_a <= 1e-24 || !det_a.is_finite() {
                break;
            }

            let step_vx = (a11 * b0 - a01 * b1) / det_a;
            let step_vy = (a00 * b1 - a01 * b0) / det_a;

            let mut step_scale = 1.0;
            for _ in 0..4 {
                let cand_vx = (vx_iter + step_scale * step_vx).clamp(-ctx.max_vel_x, ctx.max_vel_x);
                let cand_vy = (vy_iter + step_scale * step_vy).clamp(-ctx.max_vel_y, ctx.max_vel_y);

                let (cand_cost, cand_cnt) = Self::evaluate_alignment_objective(ctx, cand_vx, cand_vy);
                if cand_cnt >= ctx.min_core_hits && cand_cost <= local_cost {
                    local_cost = cand_cost;
                    vx_iter = cand_vx;
                    vy_iter = cand_vy;
                    if ((step_scale * step_vx).powi(2) + (step_scale * step_vy).powi(2)).sqrt()
                        < ctx.nl_policy.epsilon
                    {
                        break 'refine;
                    }
                    continue 'refine;
                }
                step_scale *= 0.5;
            }
            break;
        }

        (local_cost, vx_iter, vy_iter, iters_executed)
    }

    /// Computes the 2x2 posterior velocity covariance `P_v` at `(vx, vy)`
    /// using per-observation normalized Fisher information, bounded above by prior `P_v`.
    #[inline]
    fn compute_velocity_posterior_cov(
        ctx: &AlignmentContext<'_>,
        vx: f64,
        vy: f64,
    ) -> (f64, f64, f64) {
        let r_inner = ctx.obs_window.inner_radius;
        let r_inner_sq = r_inner * r_inner;
        let use_moving_core = r_inner > 0.0;

        let cx = ctx.obs_window.coord_x.as_slice();
        let cy = ctx.obs_window.coord_y.as_slice();
        let gx_obs = ctx.obs_window.grad_x.as_slice();
        let gy_obs = ctx.obs_window.grad_y.as_slice();
        let meas = ctx.obs_window.measurements.as_slice();
        let mask = ctx.obs_window.valid_mask.as_slice();

        let mut sum_f00 = 0.0;
        let mut sum_f01 = 0.0;
        let mut sum_f11 = 0.0;
        let mut hits = 0usize;

        for i in 0..ctx.total_elements {
            if !mask[i] {
                continue;
            }
            let r_ii = ctx.sz_sq + ctx.sx_sq * gx_obs[i] * gx_obs[i] + ctx.sy_sq * gy_obs[i] * gy_obs[i];
            if r_ii <= 1e-12 {
                continue;
            }
            let xi = cx[i] - vx * ctx.dt;
            let yi = cy[i] - vy * ctx.dt;
            if use_moving_core && (xi * xi + yi * yi) > r_inner_sq {
                continue;
            }

            let inv_r = 1.0 / r_ii;
            let (_, _, w) = Self::evaluate_shifted_pixel(
                ctx.model_x,
                ctx.schema,
                ctx.policy,
                ctx.n_spatial,
                meas[i],
                inv_r,
                inv_r.sqrt(),
                xi,
                yi,
            );
            let (gx, gy) =
                Self::evaluate_shifted_gradients(ctx.model_x, ctx.schema, ctx.n_spatial, xi, yi);
            let hx = -ctx.dt * gx;
            let hy = -ctx.dt * gy;

            sum_f00 += w * hx * hx;
            sum_f01 += w * hx * hy;
            sum_f11 += w * hy * hy;
            hits += 1;
        }

        let norm = (hits.max(1)) as f64;
        let f00 = ctx.inv_pv_xx + ctx.nl_policy.lm_lambda + sum_f00 / norm;
        let f01 = ctx.inv_pv_xy + sum_f01 / norm;
        let f11 = ctx.inv_pv_yy + ctx.nl_policy.lm_lambda + sum_f11 / norm;

        let det_f = (f00 * f11 - f01 * f01).max(1e-24);
        let pv_post_xx = (f11 / det_f).min(ctx.p_xx);
        let pv_post_yy = (f00 / det_f).min(ctx.p_yy);
        let max_cov = (pv_post_xx * pv_post_yy).sqrt() * 0.999;
        let pv_post_xy = (-f01 / det_f).clamp(-max_cov, max_cov);
        (pv_post_xx, pv_post_xy, pv_post_yy)
    }

    /// Stage 1 of horizontal advection tracking: finds the exact Bayesian MAP parcel velocity
    /// minimizing `J(v)` (data residual + prior Mahalanobis penalty) within `r_inner` by
    /// comparing the prior-seeded Gauss-Newton minimum against the Gauss-Newton polished
    /// global minimum over a Nyquist-spaced coarse grid (`step = 0.5 * r_inner`).
    #[allow(clippy::too_many_arguments)]
    pub fn align_parcel_translation<OM>(
        model: &LightweightStateModel,
        schema: &SurfaceModelSchema,
        obs_window: &DualApertureWindow,
        sensor: &OM,
        policy: &EstimationPolicy,
        nl_policy: &NonLinearPolicy,
        _ws: &mut FilterWorkspace,
        _model_ws: &mut OM::ModelWorkspace,
        dt: f64,
    ) -> Result<(f64, f64, f64, f64, f64, usize), FilterError>
    where
        OM: ObservationModel<System = SurfaceModelSchema>,
    {
        let aperture = ApertureMode::Outer;
        let total_elements = aperture.element_count(obs_window);
        let n_spatial = schema.calculate_spatial_terms_count();
        let (vx_idx, vy_idx) = schema
            .get_translation_velocity_indices()
            .ok_or(FilterError::DimensionMismatch)?;

        let r_inner = obs_window.inner_radius;
        let use_moving_core = r_inner > 0.0;

        let mut max_abs_x = 0.0f64;
        let mut max_abs_y = 0.0f64;
        let cx = obs_window.coord_x.as_slice();
        let cy = obs_window.coord_y.as_slice();
        let mask = obs_window.valid_mask.as_slice();
        for i in 0..total_elements {
            if mask[i] {
                max_abs_x = max_abs_x.max(cx[i].abs());
                max_abs_y = max_abs_y.max(cy[i].abs());
            }
        }

        let max_shift_x = if use_moving_core && max_abs_x > r_inner { max_abs_x - r_inner } else { max_abs_x };
        let max_shift_y = if use_moving_core && max_abs_y > r_inner { max_abs_y - r_inner } else { max_abs_y };
        let max_vel_x = max_shift_x / dt.abs();
        let max_vel_y = max_shift_y / dt.abs();

        let p_xx = model.p[(vx_idx, vx_idx)].max(1e-12);
        let p_xy = model.p[(vx_idx, vy_idx)];
        let p_yy = model.p[(vy_idx, vy_idx)].max(1e-12);
        let det_pv = (p_xx * p_yy - p_xy * p_xy).max(1e-24);

        let sx = sensor.sensor_error_x();
        let sy = sensor.sensor_error_y();
        let sz = sensor.sensor_error_z();

        let ctx = AlignmentContext {
            model_x: &model.x,
            schema,
            obs_window,
            policy,
            nl_policy,
            sx_sq: sx * sx,
            sy_sq: sy * sy,
            sz_sq: sz * sz,
            total_elements,
            n_spatial,
            min_core_hits: ((obs_window.valid_count_core * 2) / 3).max(n_spatial + 1),
            dt,
            vx_prior: model.x[vx_idx],
            vy_prior: model.x[vy_idx],
            p_xx,
            p_yy,
            inv_pv_xx: p_yy / det_pv,
            inv_pv_xy: -p_xy / det_pv,
            inv_pv_yy: p_xx / det_pv,
            max_vel_x,
            max_vel_y,
        };

        // Refine local convex basin around prior prediction `(vx_prior, vy_prior)`
        let init_vx = ctx.vx_prior.clamp(-max_vel_x, max_vel_x);
        let init_vy = ctx.vy_prior.clamp(-max_vel_y, max_vel_y);
        let (init_cost, _) = Self::evaluate_alignment_objective(&ctx, init_vx, init_vy);
        let (best_cost, mut best_vx, mut best_vy, mut total_iters) =
            Self::refine_velocity_basin(&ctx, init_cost, init_vx, init_vy);

        // Nyquist-spaced coarse grid search (`step = 0.5 * r_inner`) for global MAP minimum
        let step_m = if use_moving_core { 0.5 * r_inner } else { 0.5 };
        let sx_center = init_vx * dt;
        let sy_center = init_vy * dt;
        let nx_neg = ((sx_center + max_shift_x) / step_m).floor().max(0.0) as isize;
        let nx_pos = ((max_shift_x - sx_center) / step_m).floor().max(0.0) as isize;
        let ny_neg = ((sy_center + max_shift_y) / step_m).floor().max(0.0) as isize;
        let ny_pos = ((max_shift_y - sy_center) / step_m).floor().max(0.0) as isize;

        let mut grid_best = (f64::INFINITY, init_vx, init_vy);
        for ix in -nx_neg..=nx_pos {
            let vx_c = (sx_center + (ix as f64) * step_m) / dt;
            for iy in -ny_neg..=ny_pos {
                let vy_c = (sy_center + (iy as f64) * step_m) / dt;
                let (cost, cnt) = Self::evaluate_alignment_objective(&ctx, vx_c, vy_c);
                if cnt >= ctx.min_core_hits && cost < grid_best.0 {
                    grid_best = (cost, vx_c, vy_c);
                }
            }
        }

        // Polish the single global coarse-grid candidate and select strictly lower MAP objective
        if grid_best.0.is_finite() {
            let (grid_cost, grid_vx, grid_vy, grid_iters) =
                Self::refine_velocity_basin(&ctx, grid_best.0, grid_best.1, grid_best.2);
            total_iters += grid_iters;
            if grid_cost < best_cost {
                best_vx = grid_vx;
                best_vy = grid_vy;
            }
        }

        // Compute normalized 2x2 posterior velocity covariance
        let (pv_post_xx, pv_post_xy, pv_post_yy) =
            Self::compute_velocity_posterior_cov(&ctx, best_vx, best_vy);
        Ok((best_vx, best_vy, pv_post_xx, pv_post_xy, pv_post_yy, total_iters))
    }
    
    /// Stage 2 of horizontal advection tracking: compacts the `<= M_inner` shifted core
    /// observations into `ws.shifted_core_window`, runs adaptive alpha test on the stationary
    /// inner core, assimilates shape/rates strictly within `M_inner` workspace bounds,
    /// and unwinds back to Eulerian `(0, 0)` coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn assimilate_shifted_core<OM>(
        model: &mut LightweightStateModel,
        schema: &SurfaceModelSchema,
        obs_window: &DualApertureWindow,
        core_window: &mut DualApertureWindow,
        sensor: &OM,
        policy: &EstimationPolicy,
        nl_policy: &NonLinearPolicy,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace,
        dt: f64,
        vx_aligned: f64,
        vy_aligned: f64,
        pv_post_xx: f64,
        pv_post_xy: f64,
        pv_post_yy: f64,
        iters_run: usize,
    ) -> Result<TelemetryRecord, FilterError>
    where
        OM: ObservationModel<System = SurfaceModelSchema>,
    {
        let n_spatial = schema.calculate_spatial_terms_count();
        let (vx_idx, vy_idx) = schema
            .get_translation_velocity_indices()
            .ok_or(FilterError::DimensionMismatch)?;

        // Evaluate adaptive alpha & prior NIS on the stationary Inner core
        // using the uncorrupted prior predicted velocity `(vx_prior, vy_prior)` before committing Stage 1 alignment.
        let inner_count = core_window.gather_inner_core(obs_window);
        let inner_ap = ApertureMode::Inner;

        schema.evaluate_observation_physics(model, core_window, inner_ap, ws, dt)?;
        Self::zero_vector_elements_by_mask(&core_window.valid_mask, &mut ws.scratch_y, core_window, inner_ap);
        ws.prior_innovation.rows_mut(0, inner_count).copy_from(&ws.scratch_y.rows(0, inner_count));

        std::mem::swap(&mut ws.scratch_h, &mut ws.h_times_p_prior);
        sensor.measurement_matrix(schema, &core_window.coord_x, &core_window.coord_y, &mut ws.scratch_h, inner_count);
        sensor.measurement_covariance(
            &core_window.grad_x,
            &core_window.grad_y,
            &core_window.coord_x,
            &core_window.coord_y,
            &core_window.valid_mask,
            &mut ws.scratch_r,
            model_ws,
            inner_count,
        );
        Self::zero_matrix_rows_by_mask(&core_window.valid_mask, &mut ws.scratch_h, core_window, inner_ap);
        if !sensor.is_independent() {
            Self::mask_covariance_rows(&core_window.valid_mask, &mut ws.scratch_r, inner_count);
        }
        ws.p_prior_cache.copy_from(&model.p);

        let dvx = model.x[vx_idx] - vx_aligned;
        let dvy = model.x[vy_idx] - vy_aligned;
        let p_xx = model.p[(vx_idx, vx_idx)].max(1e-12);
        let p_xy = model.p[(vx_idx, vy_idx)];
        let p_yy = model.p[(vy_idx, vy_idx)].max(1e-12);
        let det_pv = (p_xx * p_yy - p_xy * p_xy).max(1e-24);
        let discrepancy_vel =
            (p_yy * dvx * dvx - 2.0 * p_xy * dvx * dvy + p_xx * dvy * dvy) / det_pv;

        let (alpha, discrepancy_index) = Self::calculate_fading_alpha(
            model, schema, sensor, policy, core_window, inner_ap, ws, discrepancy_vel, dt
        );
        std::mem::swap(&mut ws.scratch_h, &mut ws.h_times_p_prior);

        if alpha <= 0.0 {
            return Ok(Self::handle_catastrophic_recovery_fallback(
                model, schema, sensor, policy, core_window, inner_ap, ws, discrepancy_index,
            ));
        }

        // Compute prior NIS on the stationary inner core before committing Stage 1 alignment
        let total_dim = schema.total_state_dimension();
        let nis = Self::evaluate_telemetry_nis_bounded(total_dim, n_spatial, core_window, inner_ap, sensor.is_independent(), ws) as f32;

        // Cache Eulerian prior mean before Stage 1 velocity alignment mutates `model.x`
        schema.lagrangian_to_eulerian(model, ws, dt)?;
        ws.alpha_delta_view.copy_from(&ws.alpha_x_eulerian);

        // Commit Stage 1 aligned velocity and posterior velocity covariance now that structural continuity is verified
        model.x[vx_idx] = vx_aligned;
        // Commit Stage 1 aligned velocity and posterior velocity covariance now that structural continuity is verified
        model.x[vx_idx] = vx_aligned;
        model.x[vy_idx] = vy_aligned;
        model.p[(vx_idx, vx_idx)] = pv_post_xx;
        model.p[(vx_idx, vy_idx)] = pv_post_xy;
        model.p[(vy_idx, vx_idx)] = pv_post_xy;
        model.p[(vy_idx, vy_idx)] = pv_post_yy;

        // Apply centralized fading across all non-spatial tiers (including velocity)
        Self::apply_fading_factor(model, ws, alpha, n_spatial, 0, false);

        // Gather shifted parcel core W_s(v_aligned) into `core_window` (0..shifted_count <= M_inner)
        let mut shifted_count = core_window.gather_shifted_core(obs_window, vx_aligned, vy_aligned, dt);
        if shifted_count < n_spatial + 2 {
            shifted_count = core_window.gather_inner_core(obs_window);
        }

        schema.evaluate_observation_physics(model, core_window, inner_ap, ws, dt)?;
        Self::synchronize_iteration(sensor, policy, core_window, inner_ap, ws, model_ws);

        for row in 0..shifted_count {
            ws.scratch_h[(row, vx_idx)] = 0.0;
            ws.scratch_h[(row, vy_idx)] = 0.0;
        }

        let state_dim = model.x.len();
        let update_res = if sensor.is_independent() && state_dim < shifted_count {
            match Self::execute_woodbury_update(model, ws, 1e-9, shifted_count, nl_policy.lm_lambda) {
                Ok(()) => Ok(()),
                Err(FilterError::SingularMatrix) => {
                    ws.active_r_scratch
                        .view_mut((0, 0), (shifted_count, shifted_count))
                        .copy_from(&ws.scratch_r.view((0, 0), (shifted_count, shifted_count)));
                    Self::apply_joseph_dense_update(model, ws, nl_policy, shifted_count)
                }
                Err(e) => Err(e),
            }
        } else {
            ws.active_r_scratch
                .view_mut((0, 0), (shifted_count, shifted_count))
                .copy_from(&ws.scratch_r.view((0, 0), (shifted_count, shifted_count)));
            Self::apply_joseph_dense_update(model, ws, nl_policy, shifted_count)
        };

        if let Err(FilterError::SingularMatrix) = update_res {
            return Ok(Self::handle_catastrophic_recovery_fallback(
                model, schema, sensor, policy, core_window, inner_ap, ws, discrepancy_index,
            ));
        }
        update_res?;

        schema.lagrangian_to_eulerian(model, ws, dt)?;
        model.x.copy_from(&ws.alpha_x_eulerian);
        model.p.copy_from(&ws.alpha_p_eulerian);
        model.enforce_covariance_symmetry();

        // Gather stationary inner core for post-update Eulerian RMSE
        let inner_count = core_window.gather_inner_core(obs_window);
        sensor.measurement_matrix(schema, &core_window.coord_x, &core_window.coord_y, &mut ws.scratch_h, inner_count);
        Self::zero_matrix_rows_by_mask(&core_window.valid_mask, &mut ws.scratch_h, core_window, inner_ap);

         let d_kl = Self::evaluate_telemetry_d_kl(&model.x, &model.p, 0, n_spatial, total_dim, ws) as f32;
        let rmse = Self::evaluate_telemetry_rmse_bounded(&model.x, core_window, inner_ap, ws) as f32;

        Ok(TelemetryRecord {
            nis,
            d_kl,
            rmse,
            alpha: alpha as f32,
            state_discrepancy: discrepancy_index as f32,
            valid_obs_count: obs_window.valid_count_core.min(u16::MAX as usize) as u16,
            iekf_iterations: iters_run.min(u16::MAX as usize) as u16,
        })
    }

    /// Two-stage trajectory-aligned IEKF update for horizontal surface advection:
    /// 1. `align_parcel_translation`: Registers the predicted morphed polynomial inside `r_inner`.
    /// 2. `assimilate_shifted_core`: Updates surface geometry, morphing rates, and coupled covariance.
    #[inline(always)]
    pub fn update_with_translation<OM>(
        model: &mut LightweightStateModel,
        schema: &SurfaceModelSchema,
        obs_window: &DualApertureWindow,
        core_window: &mut DualApertureWindow,
        sensor: &OM,
        policy: &EstimationPolicy,
        nl_policy: &NonLinearPolicy,
        ws: &mut FilterWorkspace,
        model_ws: &mut OM::ModelWorkspace,
        dt: f64,
    ) -> Result<TelemetryRecord, FilterError>
    where
        OM: ObservationModel<System = SurfaceModelSchema>,
    {
        let aperture = ApertureMode::Outer;
        let n_spatial = schema.calculate_spatial_terms_count();

        if !aperture.verify_rank_conditioning(obs_window, n_spatial)
            || !schema.translation
            || dt.abs() < 1e-12
        {
            return Self::update_nonlinear(
                model, schema, sensor, policy, nl_policy, obs_window, core_window, ws, model_ws, dt,
            );
        }

        let (vx_aligned, vy_aligned, pv_xx, pv_xy, pv_yy, iters_run) =
            Self::align_parcel_translation(
                model, schema, obs_window, sensor, policy, nl_policy, ws, model_ws, dt,
            )?;

        Self::assimilate_shifted_core(
            model, schema, obs_window, core_window, sensor, policy, nl_policy, ws, model_ws, dt,
            vx_aligned, vy_aligned, pv_xx, pv_xy, pv_yy, iters_run,
        )
    }

    /// Computes the adaptive Mahalanobis discrepancy `discrepancy_index`,
    /// fading factor `alpha in [0, 1]`, and caches the single-epoch WLS covariance
    /// `P_WLS = (H_s^T R^-1 H_s)^-1` in `ws.nested_normal_matrix[0..n_spatial, 0..n_spatial]`.
    #[inline]
    pub fn calculate_fading_alpha<SM, OM>(
        model: &LightweightStateModel,
        system: &SM,
        sensor: &OM,
        policy: &EstimationPolicy,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        extra_discrepancy: f64,
        dt: f64,
    ) -> (f64, f64)
    where
        SM: SystemModel,
        OM: ObservationModel<System = SM>,
    {
        if !policy.adaptive {
            return (1.0, 0.0);
        }
        let n_spatial = system.observable_spatial_dimension();
        let obs_layer = sensor.observed_layer();
        let obs_offset = obs_layer * n_spatial;

        let wls_aperture = if ApertureMode::Inner.verify_rank_conditioning(obs_window, n_spatial) {
            ApertureMode::Inner
        } else {
            aperture
        };
        if Self::estimate_state_via_wls(system, sensor, obs_window, wls_aperture, ws, obs_layer).is_err() {
            return (1.0, 0.0);
        }

        ws.lu_state_scratch
            .view_mut((0, 0), (n_spatial, n_spatial))
            .copy_from(&ws.matrix_a.view((0, 0), (n_spatial, n_spatial)));
        if InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial).is_err() {
            return (1.0, 0.0);
        }
        let mut p_wls_view = ws.nested_normal_matrix.view_mut((0, 0), (n_spatial, n_spatial));
        p_wls_view.fill_with_identity();
        InPlaceLUP::solve_matrix(&ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial, &mut p_wls_view);

        if system.lagrangian_to_eulerian(model, ws, dt).is_err() {
            return (1.0, 0.0);
        }

        let mut delta_x_view = ws.alpha_delta_view.rows_mut(0, n_spatial);
        for i in 0..n_spatial {
            delta_x_view[i] = ws.alpha_x_eulerian[obs_offset + i] - ws.scratch_x[i];
        }

        let p_sub = ws.alpha_p_eulerian.view((obs_offset, obs_offset), (n_spatial, n_spatial));
        ws.lu_state_scratch.view_mut((0, 0), (n_spatial, n_spatial)).copy_from(&p_sub);
        if InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial).is_err() {
            return (1.0, 0.0);
        }

        let mut weight_vector = ws.vector_b.rows_mut(0, n_spatial);
        weight_vector.copy_from(&delta_x_view);
        InPlaceLUP::solve_vector(&ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial, &mut weight_vector);

        let dof = if extra_discrepancy > 0.0 {
            (n_spatial + 2) as f64
        } else {
            n_spatial.max(1) as f64
        };
        let discrepancy_index = (delta_x_view.dot(&weight_vector) + extra_discrepancy) / dof;
        if discrepancy_index <= policy.c0 {
            return (1.0, discrepancy_index);
        }

        let alpha = match policy.c1 {
            Some(upper_limit) => {
                if discrepancy_index >= upper_limit {
                    0.0
                } else {
                    let span = upper_limit - policy.c0;
                    ((upper_limit - discrepancy_index) / span).clamp(0.0, 1.0)
                }
            }
            None => {
                let ratio = policy.c0 / discrepancy_index;
                (ratio * ratio).clamp(0.0, 1.0)
            }
        };
        (alpha, discrepancy_index)
    }

    /// Centralized fading-memory relaxation anchored to the single-epoch WLS covariance
    /// `P_WLS` stored in `ws.nested_normal_matrix[0..n_spatial, 0..n_spatial]`:
    /// P_spatial <- alpha * P_spatial + (1 - alpha) * P_WLS
    /// P_kin     <- (alpha + (1 - alpha) * Tr(P_WLS) / Tr(P_spatial_prior)) * P_kin
    #[inline]
    fn apply_fading_factor(
        model: &mut LightweightStateModel,
        ws: &FilterWorkspace,
        alpha: f64,
        n_spatial: usize,
        obs_layer: usize,
        exclude_trailing_vel: bool,
    ) {
        if alpha >= 1.0 {
            return;
        }

        let total_dim = model.x.len();
        let obs_offset = obs_layer * n_spatial;
        let active_dim = if exclude_trailing_vel && total_dim > n_spatial + 2 {
            total_dim - 2
        } else {
            total_dim
        };

        let p_wls = ws.nested_normal_matrix.view((0, 0), (n_spatial, n_spatial));
        let tr_prior = model.p.view((obs_offset, obs_offset), (n_spatial, n_spatial)).trace();
        let tr_wls = p_wls.trace();
        let one_minus_alpha = 1.0 - alpha;

        // Inject sensor-grounded WLS uncertainty into the observed layer block (Layer 0 or Layer 1)
        for r in 0..n_spatial {
            for c in 0..n_spatial {
                model.p[(obs_offset + r, obs_offset + c)] += one_minus_alpha * p_wls[(r, c)];
            }
        }

        // For spatial sensors (obs_layer == 0), scale kinematic tiers; for rate sensors (obs_layer == 1),
        // preserve Layer 0 DEM/LiDAR elevation covariance untouched.
        if obs_layer == 0 && active_dim > n_spatial && tr_prior > 0.0 {
            let rate_scale = 1.0 + one_minus_alpha * (tr_wls / tr_prior);
            for r in n_spatial..active_dim {
                for c in 0..active_dim {
                    model.p[(r, c)] *= rate_scale;
                }
            }
            for r in 0..n_spatial {
                for c in n_spatial..active_dim {
                    model.p[(r, c)] *= rate_scale;
                }
            }
        }
    }

    /// Resets a divergent cell via WLS and returns reset telemetry metrics.
    #[inline(always)]
    fn handle_catastrophic_recovery_fallback<SM, OM>(
        model: &mut LightweightStateModel,
        system: &SM,
        sensor: &OM,
        policy: &EstimationPolicy,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        discrepancy_index: f64,
    ) -> TelemetryRecord
    where
        SM: SystemModel,
        OM: ObservationModel<System = SM>,
    {
        let active_dim = aperture.element_count(obs_window);
        let obs_layer = sensor.observed_layer();

        if !sensor.can_initialize() {
            // Rate-only sensor (InSAR) divergence: reset velocity/kinematic states without corrupting Layer 0 elevation
            let n_spatial = system.observable_spatial_dimension();
            let total_dim = system.total_state_dimension();
            let wls_ok = Self::estimate_state_via_wls(system, sensor, obs_window, aperture, ws, obs_layer).is_ok();

            for i in n_spatial..total_dim {
                model.x[i] = 0.0;
                for j in 0..total_dim {
                    model.p[(i, j)] = 0.0;
                    model.p[(j, i)] = 0.0;
                }
                model.p[(i, i)] = policy.init_p_diag;
            }
            if wls_ok {
                let obs_offset = obs_layer * n_spatial;
                for i in 0..n_spatial {
                    model.x[obs_offset + i] = ws.scratch_x[i];
                }
            }
            system.clear_prior_diagonals(model);
            model.enforce_covariance_symmetry();
        } else {
            let central_pixel_idx = active_dim / 2;
            let fallback_central_z = obs_window.measurements[central_pixel_idx];
            let wls_succeeded = Self::estimate_state_via_wls(system, sensor, obs_window, aperture, ws, 0).is_ok();

            Self::force_catastrophic_recovery(
                model, system,
                policy, ws, wls_succeeded,
                fallback_central_z, sensor.sensor_error_z(), active_dim,
            );
        }

        TelemetryRecord {
            nis: 0.0,
            d_kl: 0.0,
            rmse: 0.0,
            alpha: 0.0,
            state_discrepancy: discrepancy_index as f32,
            valid_obs_count: obs_window.valid_count_core.min(u16::MAX as usize) as u16,
            iekf_iterations: 0,
        }
    }

    /// Reconstructs a cells state and covariance from local spatial data density after filter divergence.
    pub fn force_catastrophic_recovery<SM: SystemModel>(
        model: &mut LightweightStateModel,
        system: &SM,
        policy: &EstimationPolicy,
        ws: &mut FilterWorkspace,
        wls_succeeded: bool,
        fallback_central_z: f64,
        sensor_error_z: f64,
        active_dim: usize,
    ) {
        let total_dim = system.total_state_dimension();
        let n_spatial = system.observable_spatial_dimension();

        if wls_succeeded {
            model.x.fill(0.0);
            for i in 0..n_spatial {
                model.x[i] = ws.scratch_x[i];
            }
        } else {
            model.x.fill(0.0);
            model.x[0] = fallback_central_z; 
        }

        let err_z_sq = sensor_error_z * sensor_error_z;

        ws.scratch_h.transpose_to(&mut ws.p_times_ht_prior);
        let h_active_view = ws.scratch_h.view((0, 0), (active_dim, ws.scratch_h.ncols()));
        let x_design = h_active_view.columns(0, n_spatial);
        let xt_design = ws.p_times_ht_prior.view((0, 0), (n_spatial, active_dim));

        // Assemble spatial Fisher Information Gram matrix: A[0..S, 0..S] = X_design^T * X_design
        ws.matrix_a.fill(0.0);
        InPlaceGemm::gemm(&mut ws.matrix_a.view_mut((0, 0), (n_spatial, n_spatial)), 1.0, &xt_design, &x_design, 0.0);
        
        // Pad trailing kinematic/advection diagonal entries with 1.0 so full D x D matrix is invertible
        for i in n_spatial..total_dim {
            ws.matrix_a[(i, i)] = 1.0;
        }

        ws.state_dim_scratch.fill_with_identity();
        model.p.fill(0.0);
        
        ws.lu_state_scratch.view_mut((0, 0), (total_dim, total_dim)).copy_from(&ws.matrix_a);

        if InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, total_dim).is_ok() {
            // Invert Gram matrix in-place: identity_block = (X_design^T * X_design)^-1
            let mut identity_block = ws.state_dim_scratch.view_mut((0, 0), (total_dim, total_dim));
            InPlaceLUP::solve_matrix(&ws.lu_state_scratch, &ws.lu_pivots, total_dim, &mut identity_block);
            
            // Scale by sensor noise variance sigma_z^2 and add geometric dilution entropy floor
            let geometric_uncertainty = identity_block.view((0, 0), (n_spatial, n_spatial)).trace() / n_spatial as f64;
            let dynamic_floor = err_z_sq * geometric_uncertainty;
            
            for r in 0..n_spatial {
                for c in 0..n_spatial {
                    model.p[(r, c)] = identity_block[(r, c)] * err_z_sq;
                    if r == c {
                        model.p[(r, c)] += dynamic_floor.max(err_z_sq); 
                    }
                }
            }
            
            for i in n_spatial..total_dim {
                model.p[(i, i)] = policy.init_p_diag;
            }
            system.clear_prior_diagonals(model);
        } else if !ws.transition_matrix.iter().all(|&v| v == 0.0) {
            // Fallback: Kinematic transition covariance expansion -> P = F * F^T
            InPlaceGemm::gemm_bt_sym(&mut model.p, 1.0, &ws.transition_matrix, &ws.transition_matrix, 0.0);
        } else {
            for i in 0..total_dim {
                // Final fallback: Uniform diagonal baseline floor -> P = init_p_diag * I_D
                model.p[(i, i)] = policy.init_p_diag;
            }
            system.clear_prior_diagonals(model);
        }

        model.enforce_covariance_symmetry();
    }

    /// Computes the full multivariate Gaussian Kullback-Leibler divergence
    /// D_KL(N(x_post, P_post) || N(x_prior, P_prior)) over the observable spatial block,
    /// using `x_prior` cached in `ws.alpha_delta_view` and `P_prior` in `ws.p_prior_cache`.
    #[inline(always)]
    fn evaluate_telemetry_d_kl(
        model_x: &DVector<f64>,
        model_p: &DMatrix<f64>,
        obs_offset: usize,
        n_spatial: usize,
        total_dim: usize,
        ws: &mut FilterWorkspace,
    ) -> f64 {
        if total_dim < obs_offset + n_spatial || n_spatial == 0 {
            return 0.0;
        }

        let prior_block = ws
            .p_prior_cache
            .view((obs_offset, obs_offset), (n_spatial, n_spatial));
        let post_block = model_p.view((obs_offset, obs_offset), (n_spatial, n_spatial));

        ws.lu_state_scratch
            .view_mut((0, 0), (n_spatial, n_spatial))
            .copy_from(&prior_block);
        if InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial).is_err() {
            return 0.0;
        }

        let mut ln_det_prior = 0.0;
        for i in 0..n_spatial {
            let diag = ws.lu_state_scratch[(i, i)].abs();
            if diag <= 1e-15 {
                return 0.0;
            }
            ln_det_prior += diag.ln();
        }

        // Mean-shift term: (x_post - x_prior)^T * P_prior^-1 * (x_post - x_prior)
        let mut dx = ws.vector_b.rows_mut(0, n_spatial);
        let mut solved_dx = ws.scratch_x.rows_mut(0, n_spatial);
        for i in 0..n_spatial {
            let diff = model_x[obs_offset + i] - ws.alpha_delta_view[obs_offset + i];
            dx[i] = diff;
            solved_dx[i] = diff;
        }
        InPlaceLUP::solve_vector(&ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial, &mut solved_dx);
        let mean_term = dx.dot(&solved_dx);

        // Covariance contraction trace: Tr(P_prior^-1 * P_post)
        let mut x_view = ws
            .k_times_h_scratch
            .view_mut((0, 0), (n_spatial, n_spatial));
        x_view.copy_from(&post_block);
        InPlaceLUP::solve_matrix(&ws.lu_state_scratch, &mut ws.lu_pivots, n_spatial, &mut x_view);
        let trace_term = x_view.trace();

        ws.lu_state_scratch
            .view_mut((0, 0), (n_spatial, n_spatial))
            .copy_from(&post_block);
        let Ok(ln_det_post) = InPlaceDeterminant::log_abs_determinant(
            &mut ws.lu_state_scratch,
            &mut ws.lu_pivots,
            n_spatial,
        ) else {
            return 0.0;
        };

        let computed_dkl =
            0.5 * (mean_term + trace_term - (n_spatial as f64) + (ln_det_prior - ln_det_post));
        if computed_dkl.is_finite() && computed_dkl > 0.0 {
            computed_dkl
        } else {
            0.0
        }
    }

    /// Computes the a priori Normalized Innovation Squared (NIS) consistency statistic
    /// in O(D^3 + D^2 M) via Woodbury for diagonal sensor noise when D < M, or O(M^3) dense otherwise.
    #[inline(always)]
    fn evaluate_telemetry_nis_bounded(
        total_dim: usize,
        n_spatial: usize,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        is_independent: bool,
        ws: &mut FilterWorkspace,
    ) -> f64 {
        let active_dim = aperture.element_count(obs_window);
        if total_dim == 0 || n_spatial == 0 || active_dim == 0 {
            return 0.0;
        }

        if is_independent && total_dim < active_dim {
            // Invert cached uninflated prior covariance -> w_inv_p = P_prior^-1 (D x D)
            ws.w_inv_p.fill_with_identity();
            ws.lu_state_scratch
                .view_mut((0, 0), (total_dim, total_dim))
                .copy_from(&ws.p_prior_cache);
            if InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, total_dim).is_err() {
                return 0.0;
            }
            InPlaceLUP::solve_matrix(&ws.lu_state_scratch, &mut ws.lu_pivots, total_dim, &mut ws.w_inv_p);

            let mut w_ht_r_inv_active = ws.w_ht_r_inv.view_mut((0, 0), (total_dim, active_dim));
            let mut h_sub_active = ws.h_times_p_prior.view_mut((0, 0), (active_dim, total_dim));
            let mut h_r_y = ws.vector_b.rows_mut(0, total_dim);
            h_r_y.fill(0.0);

            let mut sum_y_r_inv_y = 0.0;
            let max_stable_weight = 1.0 / 1e-9;

            for r_loc in 0..active_dim {
                let r_glob = aperture.map_index(r_loc, obs_window);
                let y_i = ws.prior_innovation[r_glob];
                let r_ii = ws.scratch_r[(r_glob, r_glob)];
                let w_i = if r_ii <= 1e-9 { max_stable_weight } else { 1.0 / r_ii };

                sum_y_r_inv_y += y_i * w_i * y_i;

                for d in 0..total_dim {
                    let h_ir = ws.scratch_h[(r_glob, d)];
                    let wh = w_i * h_ir;
                    h_sub_active[(r_loc, d)] = h_ir;
                    w_ht_r_inv_active[(d, r_loc)] = wh;
                    h_r_y[d] += wh * y_i;
                }
            }

            // Form state-space precision matrix: M = P_prior^-1 + H_sub^T * R_sub^-1 * H_sub (D x D)
            ws.w_mid_inv.copy_from(&ws.w_inv_p);
            InPlaceGemm::gemm(&mut ws.w_mid_inv, 1.0, &w_ht_r_inv_active, &h_sub_active, 1.0);

            ws.lu_state_scratch
                .view_mut((0, 0), (total_dim, total_dim))
                .copy_from(&ws.w_mid_inv);
            if InPlaceLUP::factorize(&mut ws.lu_state_scratch, &mut ws.lu_pivots, total_dim).is_err() {
                return 0.0;
            }
            InPlaceLUP::solve_vector(&ws.lu_state_scratch, &mut ws.lu_pivots, total_dim, &mut h_r_y);

            let mut correction = 0.0;
            for d in 0..total_dim {
                let r_glob_sum = h_r_y[d];
                let mut hr_d = 0.0;
                for r_loc in 0..active_dim {
                    let r_glob = aperture.map_index(r_loc, obs_window);
                    hr_d += w_ht_r_inv_active[(d, r_loc)] * ws.prior_innovation[r_glob];
                }
                correction += hr_d * r_glob_sum;
            }

            return (sum_y_r_inv_y - correction).max(0.0);
        }

        for r_loc in 0..active_dim {
            let r_glob = aperture.map_index(r_loc, obs_window);
            ws.transient_obs_scratch[r_loc] = ws.prior_innovation[r_glob];
            for c_loc in 0..active_dim {
                let c_glob = aperture.map_index(c_loc, obs_window);
                ws.lu_obs_scratch[(r_loc, c_loc)] = ws.scratch_r[(r_glob, c_glob)];
            }
        }

        let mut k_sub = ws.scratch_k.view_mut((0, 0), (total_dim, active_dim));
        for r_loc in 0..active_dim {
            let r_glob = aperture.map_index(r_loc, obs_window);
            for d in 0..total_dim {
                k_sub[(d, r_loc)] = ws.scratch_h[(r_glob, d)];
            }
        }

        // Must NEVER mutate `ws.scratch_h` due to downstream updates
        for r_loc in 0..active_dim {
            let r_glob = aperture.map_index(r_loc, obs_window);
            ws.transient_obs_scratch[r_loc] = ws.prior_innovation[r_glob];
            for c_loc in 0..active_dim {
                let c_glob = aperture.map_index(c_loc, obs_window);
                ws.lu_obs_scratch[(r_loc, c_loc)] = ws.scratch_r[(r_glob, c_glob)];
            }
        }

        // Pack sub-rows of H into `ws.w_ht_r_inv` transposed (D x active_dim) as read-only source,
        // and compute H_sub * P_prior via `ws.w_ht_r_inv`
        let mut h_sub_buf = ws.w_ht_r_inv.view_mut((0, 0), (total_dim, active_dim));
        for r_loc in 0..active_dim {
            let r_glob = aperture.map_index(r_loc, obs_window);
            for d in 0..total_dim {
                h_sub_buf[(d, r_loc)] = ws.scratch_h[(r_glob, d)];
            }
        }

        // Compute P_prior * H_sub^T (D x active_dim) into `ws.scratch_k`
        let mut p_ht_active = ws.scratch_k.view_mut((0, 0), (total_dim, active_dim));
        InPlaceGemm::gemm(&mut p_ht_active, 1.0, &ws.p_prior_cache, &h_sub_buf, 0.0);

        // Assemble innovation covariance: S = H_sub * (P_prior * H_sub^T) + R_sub (active_dim x active_dim)
        let mut s_active = ws.lu_obs_scratch.view_mut((0, 0), (active_dim, active_dim));
        for r_loc in 0..active_dim {
            for c_loc in r_loc..active_dim {
                let mut dot = 0.0;
                for d in 0..total_dim {
                    dot += h_sub_buf[(d, r_loc)] * p_ht_active[(d, c_loc)];
                }
                s_active[(r_loc, c_loc)] += dot;
                s_active[(c_loc, r_loc)] = s_active[(r_loc, c_loc)];
            }
        }

        if InPlaceLUP::factorize(&mut ws.lu_obs_scratch, &mut ws.lu_pivots, active_dim).is_err() {
            return 0.0;
        }

        let mut v_prime_active = ws.transient_obs_scratch.rows_mut(0, active_dim);
        InPlaceLUP::solve_vector(&ws.lu_obs_scratch, &mut ws.lu_pivots, active_dim, &mut v_prime_active);

        let mut nis = 0.0;
        for r_loc in 0..active_dim {
            let r_glob = aperture.map_index(r_loc, obs_window);
            nis += ws.prior_innovation[r_glob] * v_prime_active[r_loc];
        }
        nis
    }

    /// Computes the a posteriori root-mean-square residual error across valid observations.
    #[inline(always)]
    fn evaluate_telemetry_rmse_bounded(
        model_x: &DVector<f64>,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
    ) -> f64 {
        let count = aperture.element_count(obs_window);
        let full_dim = obs_window.measurements.len();
        let h_full = ws.scratch_h.view((0, 0), (full_dim, ws.scratch_h.ncols()));
        let mut v_prime_active = ws.transient_obs_scratch.rows_mut(0, full_dim);
        v_prime_active.copy_from(&obs_window.measurements.rows(0, full_dim));
        v_prime_active.gemv(-1.0, &h_full, model_x, 1.0);

        let mut sum_squared_error = 0.0;
        let mut valid_count = 0.0;

        for logical_i in 0..count {
            let i = aperture.map_index(logical_i, obs_window);
            if obs_window.valid_mask[i] {
                let err = v_prime_active[i];
                sum_squared_error += err * err;
                valid_count += 1.0;
            }
        }

        if valid_count > 0.0 {
            (sum_squared_error / valid_count).sqrt()
        } else {
            0.0
        }
    }
}
