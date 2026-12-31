use nalgebra::{DMatrix, DVector};
use crate::system_models::{SurfaceModelSchema, TimeScale};
use super::ObservationModel;

pub struct InsarWorkspace {
    pub diagonal_variances: Vec<f64>,
}

/// # Differential InSAR Line-of-Sight (LOS) Rate Observation Model
///
/// Maps spatial windows of LOS displacement (in meters over `interferogram_dt`)
/// onto Layer 1 (n_spatial..2*n_spatial) vertical velocity polynomial coefficients
/// and optional horizontal advection (v_x, v_y), with SOAR atmospheric correlation in R.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InsarSensorModel {
    /// Target-to-sensor unit vector East component: `-sin(incidence) * cos(heading)`
    pub look_vector_x: f64,
    /// Target-to-sensor unit vector North component: `+sin(incidence) * sin(heading)`
    pub look_vector_y: f64,
    /// Target-to-sensor unit vector Up component: `+cos(incidence)`
    pub look_vector_z: f64,

    /// Baseline 1-sigma LOS measurement noise in meters (used when coherence is absent or as noise floor)
    pub base_los_error_m: f64,
    /// Unmodeled horizontal velocity 1-sigma prior (m / TimeScale) added to R when `schema.translation == false`
    pub unmodeled_horiz_vel_error: f64,
    /// SOAR atmospheric spatial correlation distance in meters
    pub correlation_length: f64,
    /// Elapsed baseline `dt` (in schema `TimeScale` units) spanned by the interferogram (1.0 for velocity maps)
    pub interferogram_dt: f64,
    /// True when `correlation_length <= 0.0` (enables fast Woodbury / diagonal WLS path)
    pub is_independent: bool,
}

impl InsarSensorModel {
    pub fn new(
        heading_deg: f64,
        incidence_angle_deg: f64,
        base_los_error_m: f64,
        unmodeled_horiz_vel_error: f64,
        correlation_length: f64,
        interferogram_dt: f64,
    ) -> Self {
        let heading_rad = heading_deg.to_radians();
        let incidence_rad = incidence_angle_deg.to_radians();

        // Right-looking SAR target-to-satellite unit vector
        let e_x = -incidence_rad.sin() * heading_rad.cos();
        let e_y = incidence_rad.sin() * heading_rad.sin();
        let e_z = incidence_rad.cos();

        Self {
            look_vector_x: e_x,
            look_vector_y: e_y,
            look_vector_z: e_z,
            base_los_error_m,
            unmodeled_horiz_vel_error,
            correlation_length,
            interferogram_dt,
            is_independent: correlation_length <= 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_timestamps(
        heading_deg: f64,
        incidence_angle_deg: f64,
        base_los_error_m: f64,
        unmodeled_horiz_vel_error: f64,
        correlation_length: f64,
        ref_timestamp_sec: i64,
        sec_timestamp_sec: i64,
        time_scale: TimeScale,
    ) -> Result<Self, String> {
        if sec_timestamp_sec <= ref_timestamp_sec {
            return Err(format!(
                "Invalid InSAR interferogram baseline: sec timestamp ({}) must be strictly greater than ref timestamp ({}).",
                sec_timestamp_sec, ref_timestamp_sec
            ));
        }

        let interferogram_dt = time_scale.calculate_dt(sec_timestamp_sec, ref_timestamp_sec);
        Ok(Self::new(
            heading_deg,
            incidence_angle_deg,
            base_los_error_m,
            unmodeled_horiz_vel_error,
            correlation_length,
            interferogram_dt,
        ))
    }

    /// Convenience constructor for pre-decomposed Level-3 Vertical (Ortho) rasters (incidence = 0)
    /// using an explicit interferogram_dt (pass 1.0 for mean velocity maps in m / TimeScale).
    pub fn vertical_ortho(
        base_vertical_error_m: f64,
        correlation_length: f64,
        interferogram_dt: f64,
    ) -> Self {
        Self::new(0.0, 0.0, base_vertical_error_m, 0.0, correlation_length, interferogram_dt)
    }

    /// Convenience constructor for pre-decomposed Level-3 Vertical (Ortho) cumulative displacement
    /// rasters computed directly from acquisition timestamps.
    pub fn vertical_ortho_from_timestamps(
        base_vertical_error_m: f64,
        correlation_length: f64,
        ref_timestamp_sec: i64,
        sec_timestamp_sec: i64,
        time_scale: TimeScale,
    ) -> Result<Self, String> {
        Self::from_timestamps(
            0.0,
            0.0,
            base_vertical_error_m,
            0.0,
            correlation_length,
            ref_timestamp_sec,
            sec_timestamp_sec,
            time_scale,
        )
    }

    #[inline(always)]
    fn compute_pixel_variance(&self, gamma: f64) -> f64 {
        let base_var = self.base_los_error_m * self.base_los_error_m;
        let clamped_gamma = gamma.clamp(0.05, 1.0);
        base_var / (clamped_gamma * clamped_gamma)
    }
}

impl ObservationModel for InsarSensorModel {
    type System = SurfaceModelSchema;
    type ModelWorkspace = InsarWorkspace;

    #[inline]
    fn create_model_workspace(&self, max_observation_dim: usize) -> Self::ModelWorkspace {
        InsarWorkspace {
            diagonal_variances: vec![0.0; max_observation_dim],
        }
    }

    #[inline] fn sensor_error_x(&self) -> f64 { self.base_los_error_m * self.look_vector_x.abs() }
    #[inline] fn sensor_error_y(&self) -> f64 { self.base_los_error_m * self.look_vector_y.abs() }
    #[inline] fn sensor_error_z(&self) -> f64 { self.base_los_error_m * self.look_vector_z.abs() }
    #[inline] fn is_independent(&self) -> bool { self.is_independent }

    #[inline]
    fn observed_layer(&self) -> usize {
        1
    }

    #[inline]
    fn can_initialize(&self) -> bool {
        false
    }

    #[inline]
    fn measurement_diagonal_variances(
        &self,
        grad_x: &DVector<f64>,
        _grad_y: &DVector<f64>,
        valid_mask: &DVector<bool>,
        out_variances: &mut [f64],
        active_dim: usize,
    ) {
        for i in 0..active_dim {
            if valid_mask[i] {
                out_variances[i] = self.compute_pixel_variance(grad_x[i]);
            } else {
                out_variances[i] = 1.0;
            }
        }
    }

    #[inline(always)]
    fn measurement_matrix(
        &self,
        _schema: &SurfaceModelSchema,
        _coord_x: &DVector<f64>,
        _coord_y: &DVector<f64>,
        _h_matrix: &mut DMatrix<f64>,
        _active_dim: usize,
    ) {
        todo!();
    }

    #[inline]
    fn measurement_covariance(
        &self,
        _grad_x: &DVector<f64>,
        _grad_y: &DVector<f64>,
        _coord_x: &DVector<f64>,
        _coord_y: &DVector<f64>,
        _valid_mask: &DVector<bool>,
        _r_matrix: &mut DMatrix<f64>,
        _model_ws: &mut Self::ModelWorkspace,
        _active_dim: usize,
    ) {
        todo!();
    }
}
