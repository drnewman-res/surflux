use nalgebra::{DMatrix, DVector};
use crate::system_models::KinematicSurfaceSchema;
use super::ObservationModel;

pub struct RasterWorkspace {
    pub diagonal_variances: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElevationSensorModel {
    pub sensor_error_x: f64,
    pub sensor_error_y: f64,
    pub sensor_error_z: f64,
    pub correlation_length: f64,
    pub is_independent: bool,
}

impl ElevationSensorModel {
    pub fn new(error_x: f64, error_y: f64, error_z: f64, correlation_length: f64) -> Self {
        Self {
            sensor_error_x: error_x,
            sensor_error_y: error_y,
            sensor_error_z: error_z,
            correlation_length,
            is_independent: correlation_length <= 0.0,
        }
    }
}

impl ObservationModel for ElevationSensorModel {
    type System = KinematicSurfaceSchema;
    type ModelWorkspace = RasterWorkspace;

    #[inline]
    fn create_model_workspace(&self, max_observation_dim: usize) -> Self::ModelWorkspace {
        RasterWorkspace {
            diagonal_variances: vec![0.0; max_observation_dim], // Sized to the max dim
        }
    }

    #[inline]
    fn sensor_error_x(&self) -> f64 { self.sensor_error_x }
    #[inline]
    fn sensor_error_y(&self) -> f64 { self.sensor_error_y }
    #[inline]
    fn sensor_error_z(&self) -> f64 { self.sensor_error_z }
    #[inline]
    fn is_independent(&self) -> bool { self.is_independent }

    #[inline]
    fn measurement_diagonal_variances(
        &self,
        grad_x: &DVector<f64>,
        grad_y: &DVector<f64>,
        valid_mask: &DVector<bool>,
        out_variances: &mut [f64],
        active_dim: usize,
    ) {
        let err_x_sq = self.sensor_error_x * self.sensor_error_x;
        let err_y_sq = self.sensor_error_y * self.sensor_error_y;
        let err_z_sq = self.sensor_error_z * self.sensor_error_z;

        for i in 0..active_dim {
            if valid_mask[i] {
                out_variances[i] =
                    err_z_sq + (err_x_sq * grad_x[i] * grad_x[i]) + (err_y_sq * grad_y[i] * grad_y[i]);
            } else {
                out_variances[i] = 1.0;
            }
        }
    }

    #[inline(always)]
    fn measurement_matrix(
        &self,
        schema: &KinematicSurfaceSchema,
        coord_x: &DVector<f64>,
        coord_y: &DVector<f64>,
        h_matrix: &mut DMatrix<f64>,
        active_dim: usize,
    ) {
        let n_spatial = schema.calculate_spatial_terms_count();
        
        // Zero out only the active sub-rows to be populated
        h_matrix.rows_mut(0, active_dim).fill(0.0);

        for i in 0..active_dim {
            for col_idx in 0..n_spatial {
                h_matrix[(i, col_idx)] = schema.calculate_basis_coefficient(col_idx, coord_x[i], coord_y[i]);
            }
        }
    }

    #[inline]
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
    ) {
        // Zero out the active sub-matrix quadrant inside R
        r_matrix.view_mut((0, 0), (active_dim, active_dim)).fill(0.0);

        // Ensure the internal scratch vector matches at least the current active size
        if model_ws.diagonal_variances.len() < active_dim {
            model_ws.diagonal_variances.resize(active_dim, 0.0);
        }

        let err_x_sq = self.sensor_error_x * self.sensor_error_x;
        let err_y_sq = self.sensor_error_y * self.sensor_error_y;
        let err_z_sq = self.sensor_error_z * self.sensor_error_z;

        // Compute non-isometric terrain-gradient base variances onto the active diagonal segment
        for i in 0..active_dim {
            let mask_multiplier = if valid_mask[i] { 1.0 } else { 0.0 };
            let inverse_mask = 1.0 - mask_multiplier;

            let active_variance = err_z_sq + (err_x_sq * grad_x[i] * grad_x[i]) + (err_y_sq * grad_y[i] * grad_y[i]);
            
            // Masked out items settle at 1.0 to preserve invertibility
            let final_variance = (active_variance * mask_multiplier) + (1.0 * inverse_mask);

            model_ws.diagonal_variances[i] = final_variance;
            r_matrix[(i, i)] = final_variance;
        }

        // Bypasses the expensive cross-covariance path if the sensor profile is independent
        if self.is_independent {
            return;
        }

        // Pairwise cross-covariance calculation (SOAR) restricted to active aperture
        for i in 0..active_dim {
            if !valid_mask[i] { continue; } 
            
            let xi = coord_x[i];
            let yi = coord_y[i];
            let var_i = model_ws.diagonal_variances[i];

            for j in (i + 1)..active_dim {
                if !valid_mask[j] { continue; }

                let dx = xi - coord_x[j];
                let dy = yi - coord_y[j];
                let distance = ((dx * dx) + (dy * dy)).sqrt();

                let scaled_distance = distance / self.correlation_length;
                let correlation = (1.0 + scaled_distance) * (-scaled_distance).exp();
                let covariance_value = (var_i * model_ws.diagonal_variances[j]).sqrt() * correlation;

                r_matrix[(i, j)] = covariance_value;
                r_matrix[(j, i)] = covariance_value;
            }
        }
    }
}
