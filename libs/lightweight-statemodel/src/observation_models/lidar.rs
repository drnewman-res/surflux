use nalgebra::{DMatrix, DVector};
use crate::system_models::KinematicSurfaceSchema;
use super::ObservationModel;

pub struct LidarWorkspace {
    pub diagonal_variances: Vec<f64>,
}

/// Specialized LiDAR Observation Sensor Model
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidarSensorModel {
    pub sensor_error_x: f64,
    pub sensor_error_y: f64,
    pub sensor_error_z: f64,
    pub is_independent: bool,
}

impl LidarSensorModel {
    pub fn new(error_x: f64, error_y: f64, error_z: f64) -> Self {
        Self {
            sensor_error_x: error_x,
            sensor_error_y: error_y,
            sensor_error_z: error_z,
            is_independent:true,
        }
    }
}

impl ObservationModel for LidarSensorModel {
    type System = KinematicSurfaceSchema;
    type ModelWorkspace = LidarWorkspace;

    #[inline]
    fn create_model_workspace(&self, max_observation_dim: usize) -> Self::ModelWorkspace {
        LidarWorkspace {
            diagonal_variances: vec![0.0; max_observation_dim], // Pre-allocated to Max dim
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
        
        // Zero out only the rows to be computd
        h_matrix.rows_mut(0, active_dim).fill(0.0);

        for i in 0..active_dim {
            for col_idx in 0..n_spatial {
                h_matrix[(i, col_idx)] = schema.calculate_basis_coefficient(col_idx, coord_x[i], coord_y[i]);
            }
        }
    }

    /// Propagates independent horizontal and vertical sensor uncertainty components.
    #[inline]
    fn measurement_covariance(
        &self,
        grad_x: &DVector<f64>,
        grad_y: &DVector<f64>,
        _coord_x: &DVector<f64>,
        _coord_y: &DVector<f64>,
        valid_mask: &DVector<bool>,
        r_matrix: &mut DMatrix<f64>,
        _model_ws: &mut Self::ModelWorkspace,
        active_dim: usize,
    ) {
        // Ensure the active sub-matrix area is clean
        r_matrix.view_mut((0, 0), (active_dim, active_dim)).fill(0.0);

        let err_x_sq = self.sensor_error_x * self.sensor_error_x;
        let err_y_sq = self.sensor_error_y * self.sensor_error_y;
        let err_z_sq = self.sensor_error_z * self.sensor_error_z;

        for i in 0..active_dim {
            let mask_multiplier = if valid_mask[i] { 1.0 } else { 0.0 };
            let inverse_mask = 1.0 - mask_multiplier;

            let active_variance = err_z_sq + (err_x_sq * grad_x[i] * grad_x[i]) + (err_y_sq * grad_y[i] * grad_y[i]);
            
            // R=1.0 to guarantee invertibility
            let final_variance = (active_variance * mask_multiplier) + (1.0 * inverse_mask);
            r_matrix[(i, i)] = final_variance;
        }
    }
}
