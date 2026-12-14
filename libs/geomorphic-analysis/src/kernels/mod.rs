pub mod geometry;
pub mod morphodynamics;
pub mod non_local;
pub mod telemetry;
pub mod uncertainty;
pub mod geomorphic_registry;

use std::cell::RefCell;
use nalgebra::{Matrix2, Vector2};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use lightweight_statemodel::linear_algebra::InPlaceLUP;
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::system_models::SurfaceModelSchema;
use lightweight_statemodel::telemetry::TelemetryRecord;

use uncertainty::CovariancePartition;

/// 1-argument signature returning f64
pub type StateSpaceFn = fn(view: &GeomorphicStateView) -> f64;
/// Signature for sidecar telemetry functions returning f64
pub type TelemetryFn = fn(record: &TelemetryRecord) -> f64;
pub enum LayerExecutionTrack {
    StateSpace(StateSpaceFn),
    Telemetry(TelemetryFn),
}

/// ## Physical Reference Frame for State Extraction
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReferenceFrame {
    /// Fixed ground coordinate frame: unwinds horizontal advection
    #[default]
    Eulerian,
    /// Moving material parcel frame: evaluates raw Lagrangian state coefficients.
    Lagrangian,
}

/// ## Centralized Parameter Request Identifiers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterRequest {
    /// Spatial land-surface derivatives: (x_derivative_order, y_derivative_order)
    Derivative { x_order: usize, y_order: usize, frame: ReferenceFrame},
    
    /// Kinematic evolution rates: (x_derivative_order, y_derivative_order, kinematic_order)
    Kinematic { x_order: usize, y_order: usize, k_order: usize, frame: ReferenceFrame, apply_weighting: bool },
    
    /// Lateral advection horizontal translation velocity component in the X axis (v_x)
    TranslationX { apply_weighting: bool },
    
    /// Lateral advection horizontal translation velocity component in the Y axis (v_y)
    TranslationY { apply_weighting: bool },
}

pub struct GeomorphicWorkspace {
    pub scratch_mat: nalgebra::DMatrix<f64>,
    pub scratch_vec: nalgebra::DVector<f64>,
    pub jacobian_vec: nalgebra::DVector<f64>,
    pub pivots: Vec<usize>,
    pub frame_x: nalgebra::DVector<f64>,
    pub frame_p: nalgebra::DMatrix<f64>,
    pub frame_j: nalgebra::DMatrix<f64>,
    pub frame_tmp: nalgebra::DMatrix<f64>,
    pub cached_frame: Option<ReferenceFrame>,
}

impl GeomorphicWorkspace {
    pub fn new(max_dim: usize) -> Self {
        Self {
            scratch_mat: nalgebra::DMatrix::zeros(max_dim, max_dim),
            scratch_vec: nalgebra::DVector::zeros(max_dim),
            jacobian_vec: nalgebra::DVector::zeros(max_dim),
            pivots: vec![0; max_dim],
            frame_x: nalgebra::DVector::zeros(max_dim),
            frame_p: nalgebra::DMatrix::zeros(max_dim, max_dim),
            frame_j: nalgebra::DMatrix::zeros(max_dim, max_dim),
            frame_tmp: nalgebra::DMatrix::zeros(max_dim, max_dim),
            cached_frame: None,
        }
    }
}

pub struct GeomorphicStateView<'a> {
    pub cell: &'a LightweightStateModel,
    pub ws: &'a RefCell<GeomorphicWorkspace>,
    pub schema: SurfaceModelSchema,
    pub dt: f64,
    pub pixel_scale_x: f64,
    pub pixel_scale_y: f64,
    pub prob_weighted: bool,
    pub frame: ReferenceFrame,
}

impl<'a> GeomorphicStateView<'a> {
    #[inline(always)]
    pub fn new(
        cell: &'a LightweightStateModel, 
        ws: &'a RefCell<GeomorphicWorkspace>,
        schema: SurfaceModelSchema, 
        dt: f64, 
        pixel_scale_x: f64,
        pixel_scale_y: f64,
        prob_weighted: bool,
        frame: ReferenceFrame,
    ) -> Self {
        Self { cell, ws, schema, dt, pixel_scale_x, pixel_scale_y, prob_weighted , frame }
    }

    /// Pulls a raw coefficient directly out of the state vector.
    /// Out-of-bounds indices default to 0.0.
    #[inline(always)]
    pub fn coefficient(&self, index: usize) -> f64 {
        self.cell.x.get(index).copied().unwrap_or(0.0)
    }

    /// ## Universal Parameter Gateway
    /// 
    /// Programmatically transforms lateral advection cross-talk across all spatial,
    /// kinematic velocity, and acceleration layers to return the requested frame.
    #[inline(always)]
    pub fn extract_parameter(&self, request: ParameterRequest) -> f64 {
        match request {
            ParameterRequest::Derivative { x_order, y_order, frame } => {
                match frame {
                    ReferenceFrame::Eulerian => self
                        .schema
                        .evaluate_derivative_term(&self.cell.x, x_order, y_order, 0)
                        .map(|(val, _, _)| val)
                        .unwrap_or(0.0),
                    ReferenceFrame::Lagrangian => self
                        .schema
                        .evaluate_lagrangian_spatial_derivative(&self.cell.x, x_order, y_order, self.dt),
                }
            },
            
            ParameterRequest::Kinematic { x_order, y_order, k_order, frame, apply_weighting } => {
                let (val, variance) = if frame == ReferenceFrame::Eulerian && self.schema.translation {
                    self.schema.evaluate_eulerian_rate_with_variance(&self.cell.x, &self.cell.p, x_order, y_order, k_order)
                } else if let Some((raw_val, idx, scale)) = self.schema.evaluate_derivative_term(&self.cell.x, x_order, y_order, k_order) {
                    (raw_val, scale * scale * self.cell.p[(idx, idx)])
                } else {
                    (0.0, 0.0)
                };

                if self.prob_weighted && apply_weighting {
                    let weight = if variance > 1e-12 {
                        let epsilon = (val * val) / variance;
                        if let Ok(chi) = ChiSquared::new(1.0) { chi.cdf(epsilon) } else { 1.0 }
                    } else {
                        0.0
                    };
                    val * weight
                } else {
                    val
                }
            },
            
            ParameterRequest::TranslationX { apply_weighting: _ } => {
                let v_x = self.schema.get_translation_velocity_indices()
                    .map(|(vx, _)| self.coefficient(vx)).unwrap_or(0.0);
                if self.prob_weighted {
                    let base_req = ParameterRequest::TranslationX { apply_weighting: false };
                    v_x * self.calculate_nees_probability(CovariancePartition::Individual(base_req))
                } else {
                    v_x
                }
            },
            ParameterRequest::TranslationY { apply_weighting: _ } => {
                let v_y = self.schema.get_translation_velocity_indices()
                    .map(|(_, vy)| self.coefficient(vy)).unwrap_or(0.0);
                if self.prob_weighted {
                    let base_req = ParameterRequest::TranslationY { apply_weighting: false };
                    v_y * self.calculate_nees_probability(CovariancePartition::Individual(base_req))
                } else {
                    v_y
                }
            },
        }
    }

    /// ## Universal NEES Probability
    /// 
    /// Evaluates individual or joint block changes against background tracking 
    /// uncertainties using the inverse Chi-squared cumulative distribution function.
    pub fn calculate_nees_probability(&self, subset: CovariancePartition) -> f64 {
        if let CovariancePartition::Individual(req) = subset {
            let (val, var) = match req {
                ParameterRequest::Derivative { x_order, y_order, frame } => {
                    match frame {
                        ReferenceFrame::Eulerian => {
                            if let Some((v, idx, scale)) = self.schema.evaluate_derivative_term(&self.cell.x, x_order, y_order, 0) {
                                (v, scale * scale * self.cell.p[(idx, idx)])
                            } else {
                                (0.0, 0.0)
                            }
                        }
                        ReferenceFrame::Lagrangian => {
                            let ws = &mut *self.ws.borrow_mut();
                            self.schema.project_hybrid_to_lagrangian_in_place(
                                &self.cell.x,
                                &self.cell.p,
                                self.dt,
                                &mut ws.frame_x,
                                &mut ws.frame_p,
                                &mut ws.frame_j,
                                &mut ws.frame_tmp,
                            );
                            if let Some((v, idx, scale)) = self.schema.evaluate_derivative_term(&ws.frame_x, x_order, y_order, 0) {
                                (v, scale * scale * ws.frame_p[(idx, idx)])
                            } else {
                                (0.0, 0.0)
                            }
                        }
                    }
                }
                ParameterRequest::Kinematic { x_order, y_order, k_order, frame, .. } => {
                    if frame == ReferenceFrame::Eulerian && self.schema.translation {
                        self.schema.evaluate_eulerian_rate_with_variance(&self.cell.x, &self.cell.p, x_order, y_order, k_order)
                    } else if let Some((v, idx, scale)) = self.schema.evaluate_derivative_term(&self.cell.x, x_order, y_order, k_order) {
                        (v, scale * scale * self.cell.p[(idx, idx)])
                    } else {
                        (0.0, 0.0)
                    }
                }
                ParameterRequest::TranslationX { .. } => {
                    if let Some((vx_idx, _)) = self.schema.get_translation_velocity_indices() {
                        (self.coefficient(vx_idx), self.cell.p[(vx_idx, vx_idx)])
                    } else {
                        (0.0, 0.0)
                    }
                }
                ParameterRequest::TranslationY { .. } => {
                    if let Some((_, vy_idx)) = self.schema.get_translation_velocity_indices() {
                        (self.coefficient(vy_idx), self.cell.p[(vy_idx, vy_idx)])
                    } else {
                        (0.0, 0.0)
                    }
                }
            };

            if var <= 1e-18 || var.is_nan() || val.is_nan() {
                return 0.0;
            }
            let epsilon = (val * val) / var;
            if let Ok(chi) = ChiSquared::new(1.0) {
                return chi.cdf(epsilon);
            }
            return 0.0;
        }

        // Joint multi-parameter block NEES via zero-allocation InPlaceLUP in `self.frame`
        let ws = &mut *self.ws.borrow_mut();
        self.ensure_pure_frame_in_workspace(ws);

        if let Some((sub_x, sub_p)) = subset.extract_sub_view(&ws.frame_x, &ws.frame_p, &self.schema) {
            let length = sub_x.len();

            ws.scratch_mat.view_mut((0, 0), (length, length)).copy_from(&sub_p);
            let mut rhs = ws.scratch_vec.rows_mut(0, length);
            rhs.copy_from(&sub_x);

            if InPlaceLUP::factorize(&mut ws.scratch_mat, &mut ws.pivots, length).is_ok() {
                InPlaceLUP::solve_vector(&ws.scratch_mat, &mut ws.pivots, length, &mut rhs);
                let epsilon = sub_x.dot(&rhs);
                if !epsilon.is_nan() && epsilon > 0.0 {
                    if let Ok(chi) = ChiSquared::new(length as f64) {
                        return chi.cdf(epsilon);
                    }
                }
            }
        }

        0.0
    }

    /// Extracts a spatial partial derivative `(x_order, y_order)` on a given `layer`,
    /// automatically integrating by `dt^layer / layer!` for kinematic tiers (`layer >= 1`).
    #[inline(always)]
    pub fn extract_surface_derivative(
        &self,
        x_order: usize,
        y_order: usize,
        k_order: usize,
        frame: ReferenceFrame,
        integrate_dt: bool,
    ) -> f64 {
        if k_order == 0 {
            self.extract_parameter(ParameterRequest::Derivative {
                x_order,
                y_order,
                frame,
            })
        } else {
            let val = self.extract_parameter(ParameterRequest::Kinematic {
                x_order,
                y_order,
                k_order,
                frame,
                apply_weighting: self.prob_weighted,
            });

            if integrate_dt {
                let factorial = SurfaceModelSchema::factorial(k_order);
                val * (self.dt.powi(k_order as i32) / factorial)
            } else {
                val
            }
        }
    }

    #[inline]
    pub fn ensure_pure_frame_in_workspace(&self, ws: &mut GeomorphicWorkspace) {
        self.ensure_frame_in_workspace(ws, self.frame);
    }

    #[inline]
    pub fn ensure_frame_in_workspace(
        &self,
        ws: &mut GeomorphicWorkspace,
        target_frame: ReferenceFrame,
    ) {
        if ws.cached_frame == Some(target_frame) {
            return;
        }

        if !self.schema.translation {
            ws.frame_x.copy_from(&self.cell.x);
            ws.frame_p.copy_from(&self.cell.p);
        } else {
            match target_frame {
                ReferenceFrame::Eulerian => {
                    self.schema.project_hybrid_to_eulerian_in_place(
                        &self.cell.x,
                        &self.cell.p,
                        &mut ws.frame_x,
                        &mut ws.frame_p,
                        &mut ws.frame_j,
                        &mut ws.frame_tmp,
                    );
                }
                ReferenceFrame::Lagrangian => {
                    self.schema.project_hybrid_to_lagrangian_in_place(
                        &self.cell.x,
                        &self.cell.p,
                        self.dt,
                        &mut ws.frame_x,
                        &mut ws.frame_p,
                        &mut ws.frame_j,
                        &mut ws.frame_tmp,
                    );
                }
            }
        }

        ws.cached_frame = Some(target_frame);
    }

    /// ## Local Topographic Gradient Vector (The Jacobian)
    /// 
    /// Returns the first-order spatial surface slopes evaluated at the local pixel origin.
    #[inline(always)]
    pub fn local_jacobian(&self, frame: ReferenceFrame) -> Vector2<f64> {
        let p = self.extract_parameter(ParameterRequest::Derivative { x_order: 1, y_order: 0, frame });
        let q = self.extract_parameter(ParameterRequest::Derivative { x_order: 0, y_order: 1, frame });
        Vector2::new(p, q)
    }

    /// ## Local Topographic Curvature Matrix (The Hessian)
    /// 
    /// Returns the second-order spatial surface curvatures evaluated at the local pixel origin.
    /// Maps to the Monge gauge coordinate tensor layout:
    ///   [ d2z/dx2   d2z/dxdy ]   = [ r   s ]
    ///   [ d2z/dxdy  d2z/dy2  ]     [ s   t ]
    #[inline(always)]
    pub fn local_hessian(&self, frame: ReferenceFrame) -> Matrix2<f64> {
        let r = self.extract_parameter(ParameterRequest::Derivative { x_order: 2, y_order: 0, frame });
        let s = self.extract_parameter(ParameterRequest::Derivative { x_order: 1, y_order: 1, frame });
        let t = self.extract_parameter(ParameterRequest::Derivative { x_order: 0, y_order: 2, frame });
        
        Matrix2::new(
            r, s,
            s, t,
        )
    }

    /// ## Local Spatial Strain-Rate Tensor (`Dot_Epsilon`)
    #[inline(always)]
    pub fn local_strain_rate_tensor(&self, frame: ReferenceFrame) -> Matrix2<f64> {
        let r_dot = self.extract_parameter(ParameterRequest::Kinematic {
            x_order: 2, y_order: 0, k_order: 1, frame, apply_weighting: false,
        });
        let s_dot = self.extract_parameter(ParameterRequest::Kinematic {
            x_order: 1, y_order: 1, k_order: 1, frame, apply_weighting: false,
        });
        let t_dot = self.extract_parameter(ParameterRequest::Kinematic {
            x_order: 0, y_order: 2, k_order: 1, frame, apply_weighting: false,
        });

        Matrix2::new(
            r_dot,       0.5 * s_dot,
            0.5 * s_dot, t_dot,
        )
    }
}
