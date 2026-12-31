pub mod raster;
pub mod lidar;
pub mod insar;

pub use raster::ElevationSensorModel;
pub use lidar::LidarSensorModel;
pub use insar::InsarSensorModel;

use crate::system_models::SystemModel;
use crate::policies::EstimationPolicy;

use nalgebra::{DMatrix, DVector};

/// # Observation Model Interface
/// 
/// Enforces specific sensor physics propagation constraints across disparate sensor architectures.
/// Demands that all spatial tracking sensors document non-isometric coordinate error profiles.
pub trait ObservationModel {
    type System: SystemModel;
    type ModelWorkspace;

    fn sensor_error_x(&self) -> f64;
    fn sensor_error_y(&self) -> f64;
    fn sensor_error_z(&self) -> f64;

    fn is_independent(&self) -> bool;

    /// Computes only the diagonal sensor noise variances `R_ii` (with masked entries set to 1.0)
    /// into `out_variances[..active_dim]`, avoiding O(M^2) matrix assembly.
    fn measurement_diagonal_variances(
        &self,
        grad_x: &DVector<f64>,
        grad_y: &DVector<f64>,
        valid_mask: &DVector<bool>,
        out_variances: &mut [f64],
        active_dim: usize,
    );

    /// Instantiates a thread-local zero-allocation workspace scratchpad for the specific sensor size
    fn create_model_workspace(&self, n_observations: usize) -> Self::ModelWorkspace;

    /// Builds the linear structural polynomial design matrix (H) out of raw local coordinates
    fn measurement_matrix(
        &self,
        system: &Self::System,
        coord_x: &DVector<f64>,
        coord_y: &DVector<f64>,
        h_matrix: &mut DMatrix<f64>,
        active_dim: usize,
    );

    /// Computes the sensor instrumentation noise covariance matrix (R) 
    fn measurement_covariance(
        &self,
        grad_x: &DVector<f64>,
        grad_y: &DVector<f64>,
        coord_x: &DVector<f64>,
        coord_y: &DVector<f64>,
        valid_mask: &DVector<bool>,
        r_matrix: &mut DMatrix<f64>,
        model_ws: &mut Self::ModelWorkspace,
        active_dim: usize,
    );

    /// Which kinematic layer's polynomial block this sensor directly observes:
    /// `0` for position/elevation (DEM, LiDAR), `1` for velocity/rate (InSAR).
    #[inline]
    fn observed_layer(&self) -> usize {
        0
    }

    /// Whether this sensor can cold-start (`Uninitialized`) cells via spatial WLS.
    /// Returns `true` for absolute elevation sensors (DEM, LiDAR) and `false` for rate sensors (InSAR).
    #[inline]
    fn can_initialize(&self) -> bool {
        true
    }

    /// Optional hook to unwrap 2*PI phase ambiguities on innovation residuals `y = z - H*x_prior`.
    #[inline]
    fn post_process_innovation(
        &self,
        _valid_mask: &DVector<bool>,
        _innovation: &mut DVector<f64>,
        _active_dim: usize,
    ) {}
}

/// # Aperture Mode Toggle
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApertureMode {
    /// Use the smaller core tracking window
    Inner,
    /// Use the full context window padded for advection
    Outer,
}

impl ApertureMode {
    /// Resolves the total number of physical elements to process inside the selected aperture.
    #[inline(always)]
    pub fn element_count(&self, obs_window: &DualApertureWindow) -> usize {
        match self {
            ApertureMode::Inner => obs_window.core_indices.len(), // The count of core points
            ApertureMode::Outer => obs_window.measurements.len(),  // The maximum allocated size
        }
    }

    /// ## Central Mapping Kernel
    /// 
    /// Resolves index mapping branchlessly. If Inner is requested, it maps lookups 
    /// straight to the array index records.
    #[inline(always)]
    pub fn map_index(&self, logical_idx: usize, obs_window: &DualApertureWindow) -> usize {
        match self {
            ApertureMode::Inner => obs_window.core_indices[logical_idx],
            ApertureMode::Outer => logical_idx,
        }
    }

    /// Verifies if the selected aperture satisfies both observation count
    #[inline(always)]
    pub fn verify_rank_conditioning(&self, obs_window: &DualApertureWindow, required_spatial_terms: usize) -> bool {
        let valid_nodes = match self {
            ApertureMode::Inner => obs_window.valid_count_core,
            ApertureMode::Outer => obs_window.valid_count,
        };
        valid_nodes >= required_spatial_terms
    }
}

/// # Concentric Neighborhood Data Container
/// 
/// Documents and enforces a dual-aperture structural layout.
#[derive(Debug, Clone)]
pub struct DualApertureWindow {
    // Flattened master data containers
    pub measurements: DVector<f64>,
    pub grad_x: DVector<f64>,
    pub grad_y: DVector<f64>,
    pub coord_x: DVector<f64>,
    pub coord_y: DVector<f64>,
    pub valid_mask: DVector<bool>,
    pub valid_count: usize,
    pub valid_count_core: usize,
    /// Holds the explicit 1D coordinate indices belonging to the inner aperture.
    pub core_indices: Vec<usize>,
    pub inner_radius: f64,
    pub outer_radius: f64,
}

impl DualApertureWindow {
    /// Instantiates a new window, validates memory constraints,
    /// and runs data density tracking counts in a single pass.
    pub fn new(
        mut measurements: DVector<f64>,
        mut grad_x: DVector<f64>,
        mut grad_y: DVector<f64>,
        mut coord_x: DVector<f64>,
        mut coord_y: DVector<f64>,
        valid_mask: DVector<bool>,
        core_indices: Vec<usize>,
        inner_radius: f64,
    ) -> Result<Self, &'static str> {
        let expected_len = measurements.len();

        if grad_x.len() != expected_len 
            || grad_y.len() != expected_len 
            || coord_x.len() != expected_len 
            || coord_y.len() != expected_len 
            || valid_mask.len() != expected_len 
        {
            return Err("Dimension mismatch: Master telemetry vector lengths are inconsistent.");
        }
        for &idx in &core_indices {
            if idx >= expected_len {
                return Err("Index Out of Bounds: Core index reference points outside allocated layout matrix.");
            }
        }

        // Wipes out raw unobserved data before exposure
        for i in 0..expected_len {
            if !valid_mask[i] {
                measurements[i] = 0.0;
                coord_x[i] = 0.0;
                coord_y[i] = 0.0;
                grad_x[i] = 0.0;
                grad_y[i] = 0.0;
            }
        }

        let valid_count_core = core_indices.iter()
            .filter(|&&idx| valid_mask[idx])
            .count();
            
        let valid_count = valid_mask.iter()
            .filter(|&&v| v)
            .count();

        let mut outer_radius = inner_radius;
        for i in 0..expected_len {
            if valid_mask[i] {
                let r = coord_x[i].hypot(coord_y[i]);
                if r > outer_radius {
                    outer_radius = r;
                }
            }
        }

        let window = Self {
            measurements,
            grad_x,
            grad_y,
            coord_x,
            coord_y,
            valid_mask,
            valid_count,
            valid_count_core,
            core_indices,
            inner_radius,
            outer_radius,
        };

        Ok(window)
    }

    /// Instantiates a completely blank window container allocated once per CPU core thread.
    pub fn new_preallocated(capacity: usize) -> Self {
        Self {
            measurements: DVector::zeros(capacity),
            grad_x: DVector::zeros(capacity),
            grad_y: DVector::zeros(capacity),
            coord_x: DVector::zeros(capacity),
            coord_y: DVector::zeros(capacity),
            valid_mask: DVector::from_element(capacity, false),
            valid_count: 0,
            valid_count_core: 0,
            core_indices: Vec::with_capacity(capacity),
            inner_radius: 0.0,
            outer_radius: 0.0,
        }
    }

    /// Sweeps across the window AFTER a harvester has overwritten the memory registers.
    /// This combines data cleansing (NoData zeroing) and data density metric counts 
    /// in a single efficient cache pass.
    #[inline]
    pub fn finalize_and_sanitize(&mut self) {
        let expected_len = self.measurements.len();

        // If an index somehow overflows the active thread allocation length, it clamps out.
        for i in 0..self.core_indices.len() {
            if self.core_indices[i] >= expected_len {
                self.core_indices.truncate(i);
                break;
            }
        }

        // Wipes unobserved records to protect downstream updates
        for i in 0..expected_len {
            if !self.valid_mask[i] {
                self.measurements[i] = 0.0;
                self.coord_x[i] = 0.0;
                self.coord_y[i] = 0.0;
                self.grad_x[i] = 0.0;
                self.grad_y[i] = 0.0;
            }
        }

        self.valid_count_core = self.core_indices.iter()
            .filter(|&&idx| self.valid_mask[idx])
            .count();
            
        self.valid_count = self.valid_mask.iter()
            .filter(|&&v| v)
            .count();
    }

    /// Populates self (pre-allocated to inner core capacity) with all valid observations from `outer`
    /// whose back-projected coordinates `(x_i - vx*dt, y_i - vy*dt)` fall inside `outer.inner_radius`.
    /// Returns the number of gathered core observations (`<= self.measurements.len()`).
    #[inline]
    pub fn gather_shifted_core(&mut self, outer: &DualApertureWindow, vx: f64, vy: f64, dt: f64) -> usize {

        let cap = self.measurements.len();
        let outer_len = outer.measurements.len();
        let r_inner = outer.inner_radius;
        let r_inner_sq = r_inner * r_inner;
        let use_radius = r_inner > 0.0;

        self.core_indices.clear();
        let mut count = 0usize;

        for i in 0..outer_len {
            if count >= cap {
                break;
            }
            if !outer.valid_mask[i] {
                continue;
            }
            let xi = outer.coord_x[i] - vx * dt;
            let yi = outer.coord_y[i] - vy * dt;
            if use_radius && (xi * xi + yi * yi) > r_inner_sq {
                continue;
            }

            self.measurements[count] = outer.measurements[i];
            self.grad_x[count] = outer.grad_x[i];
            self.grad_y[count] = outer.grad_y[i];
            self.coord_x[count] = outer.coord_x[i];
            self.coord_y[count] = outer.coord_y[i];
            self.valid_mask[count] = true;
            self.core_indices.push(count);
            count += 1;
        }

        for i in count..cap {
            self.measurements[i] = 0.0;
            self.grad_x[i] = 0.0;
            self.grad_y[i] = 0.0;
            self.coord_x[i] = 0.0;
            self.coord_y[i] = 0.0;
            self.valid_mask[i] = false;
        }

        self.valid_count = count;
        self.valid_count_core = count;
        self.inner_radius = r_inner;
        count
    }

    /// Populates self (pre-allocated to inner core capacity) with the stationary `inner`
    /// observations (`outer.core_indices`) so `ApertureMode::Inner` and `ApertureMode::Outer`
    /// both map to `0..count`.
    #[inline]
    pub fn gather_inner_core(&mut self, outer: &DualApertureWindow) -> usize {
        let cap = self.measurements.len();
        let count = outer.core_indices.len().min(cap);

        self.core_indices.clear();
        let mut valid_cnt = 0usize;

        for loc_i in 0..count {
            let glob_i = outer.core_indices[loc_i];
            let is_valid = outer.valid_mask[glob_i];
            self.measurements[loc_i] = outer.measurements[glob_i];
            self.grad_x[loc_i] = outer.grad_x[glob_i];
            self.grad_y[loc_i] = outer.grad_y[glob_i];
            self.coord_x[loc_i] = outer.coord_x[glob_i];
            self.coord_y[loc_i] = outer.coord_y[glob_i];
            self.valid_mask[loc_i] = is_valid;
            self.core_indices.push(loc_i);
            if is_valid {
                valid_cnt += 1;
            }
        }

        for i in count..cap {
            self.measurements[i] = 0.0;
            self.grad_x[i] = 0.0;
            self.grad_y[i] = 0.0;
            self.coord_x[i] = 0.0;
            self.coord_y[i] = 0.0;
            self.valid_mask[i] = false;
        }

        self.valid_count = valid_cnt;
        self.valid_count_core = valid_cnt;
        self.inner_radius = outer.inner_radius;
        count
    }
}

pub struct RobustEstimationEngine;

impl RobustEstimationEngine {
    /// ## Additive Noise Inflation Block
    /// 
    /// Evaluates localized point anomalies and injects robust variance dampening
    /// exclusively into the diagonal channel. This isolates spatial outliers 
    /// without contaminating off-diagonal SOAR cross-covariance parameters.
    #[inline]
    pub fn inflate_measurement_noise(
        scratch_y: &DVector<f64>,
        scratch_r: &mut DMatrix<f64>,
        valid_mask: &DVector<bool>,
        options: &EstimationPolicy,
        scratch_v_prime: &mut DVector<f64>,
        active_dim: usize,
    ) {
        if !options.robust {
            return;
        }

        let k0 = options.k0;

        // Ensure the temporary scratchpad vector is dimensioned for the workspace
        if scratch_v_prime.len() < active_dim {
            *scratch_v_prime = DVector::zeros(active_dim);
        } else {
            scratch_v_prime.rows_mut(0, active_dim).fill(0.0);
        }

        // Extract standardized absolute residuals bounded by the active aperture
        for i in 0..active_dim {
            if valid_mask[i] {
                let base_variance = scratch_r[(i, i)];
                if base_variance > 1e-9 {
                    scratch_v_prime[i] = (scratch_y[i] / base_variance.sqrt()).abs();
                }
            }
        }

        // Additive anomaly inflation (DIAGONAL ONLY) restricted to the active aperture
        for i in 0..active_dim {
            if !valid_mask[i] { continue; }
            let v_prime_i = scratch_v_prime[i];

            if v_prime_i > k0 {
                let variance_inflation_factor = v_prime_i / k0;
                
                let current_diagonal = scratch_r[(i, i)];
                let inflated_diagonal = current_diagonal * variance_inflation_factor;
                
                // Isolate the delta required for the dynamic diagonal anomaly layer
                let added_anomaly_variance = inflated_diagonal - current_diagonal;

                // Inject onto the diagonal coordinate
                scratch_r[(i, i)] += added_anomaly_variance;
            }
        }
    }
}
