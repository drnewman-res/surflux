use nalgebra::{DMatrix, DVector, Matrix2, MatrixView, VectorView, Dyn};

use crate::kernels::{GeomorphicStateView, ParameterRequest, ReferenceFrame};

use lightweight_statemodel::linear_algebra::{InPlaceDeterminant, InPlaceSymmetricEigen};
use lightweight_statemodel::SurfaceModelSchema;

const ENTROPY_FLOOR: f64 = f64::NAN;//-50.0;
const HALF_LN_2PI_E: f64 = 1.4189385332046727; // 0.5 * ln(2 * pi * e)
const LN_DET_FLOOR: f64 = -34.538776394910684; // ln(1e-15)

/// Structural tags for covariance matrix partitions
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovariancePartition {
    /// Extract all coefficients for a specific kinematic tier (dim = m)
    Total { order: usize },
    /// Extract shape parameters exclusively: Omit intercept/constant term (dim = m - 1)
    Shape { order: usize },
    /// Extract the isolated model constant/intercept term (dim = 1)
    Constant { order: usize },
    /// Isolates exclusively the 2x2 lateral velocity tracking sub-matrix
    Velocity,
    /// Single coefficient precision pass: Extract target parameter alone via lookups (dim = 1)
    Individual(ParameterRequest),
}

impl CovariancePartition {
    /// Resolves `(start_idx, length)` for multi-dimensional covariance blocks.
    #[inline]
    pub fn resolve_block_bounds(&self, schema: &SurfaceModelSchema) -> Option<(usize, usize)> {
        let n_spatial = schema.calculate_spatial_terms_count();
        let total_dim = schema.calculate_total_state_dimension();

        let (order, start_offset, length) = match *self {
            CovariancePartition::Total { order } => (order, 0, n_spatial),
            CovariancePartition::Shape { order } => (order, 1, n_spatial - 1),
            CovariancePartition::Constant { order } => (order, 0, 1),
            CovariancePartition::Velocity => {
                let (vx_idx, _) = schema.get_translation_velocity_indices()?;
                (0, vx_idx, 2)
            }
            CovariancePartition::Individual(_) => return None,
        };

        let start_idx = order * n_spatial + start_offset;
        if start_idx + length > total_dim {
            return None;
        }
        Some((start_idx, length))
    }

    /// Zero-copy view into `(x, P)` for multi-dimensional blocks.
    #[inline]
    pub fn extract_sub_view<'a>(
        &self,
        x: &'a DVector<f64>,
        p: &'a DMatrix<f64>,
        schema: &SurfaceModelSchema,
    ) -> Option<(VectorView<'a, f64, Dyn>, MatrixView<'a, f64, Dyn, Dyn>)> {
        let (start_idx, length) = self.resolve_block_bounds(schema)?;
        Some((
            x.rows(start_idx, length),
            p.view((start_idx, start_idx), (length, length)),
        ))
    }
}

// CHI-SQUARED SIGNIFICANCE PROBABILITIES

#[inline(always)]
pub fn calculate_total_change_probability(view: &GeomorphicStateView) -> f64 {
    view.calculate_nees_probability(CovariancePartition::Total { order: 1 })
}

#[inline(always)]
pub fn calculate_shape_change_probability(view: &GeomorphicStateView) -> f64 {
    view.calculate_nees_probability(CovariancePartition::Shape { order: 1 })
}

#[inline(always)]
pub fn calculate_vertical_displacement_probability(view: &GeomorphicStateView) -> f64 {
    view.calculate_nees_probability(CovariancePartition::Constant { order: 1 })
}

// SHANNON DIFFERENTIAL ENTROPIES (NATS)

#[inline(always)]
fn calculate_partition_entropy(view: &GeomorphicStateView, partition: CovariancePartition) -> f64 {
    let ws = &mut *view.ws.borrow_mut();
    view.ensure_pure_frame_in_workspace(ws);

    if let Some((_, sub_p)) = partition.extract_sub_view(&ws.frame_x, &ws.frame_p, &view.schema) {
        let length = sub_p.nrows();
        ws.scratch_mat.view_mut((0, 0), (length, length)).copy_from(&sub_p);

        let ln_det_floor = (length as f64) * LN_DET_FLOOR;
        if let Ok(ln_det) = InPlaceDeterminant::log_abs_determinant(&mut ws.scratch_mat, &mut ws.pivots, length) {
            if ln_det > ln_det_floor {
                return (length as f64) * HALF_LN_2PI_E + 0.5 * ln_det;
            }
        }
    }
    ENTROPY_FLOOR
}

#[inline(always)]
pub fn calculate_total_tier_entropy(view: &GeomorphicStateView, order: usize) -> f64 {
    calculate_partition_entropy(view, CovariancePartition::Total { order })
}

#[inline(always)]
pub fn calculate_shape_tier_entropy(view: &GeomorphicStateView, order: usize) -> f64 {
    calculate_partition_entropy(view, CovariancePartition::Shape { order })
}

#[inline]
pub fn calculate_constant_tier_entropy(view: &GeomorphicStateView, order: usize) -> f64 {
    let ws = &mut *view.ws.borrow_mut();
    view.ensure_pure_frame_in_workspace(ws);

    if let Some((_, sub_p)) = (CovariancePartition::Constant { order })
        .extract_sub_view(&ws.frame_x, &ws.frame_p, &view.schema)
    {
        let p_c = sub_p[(0, 0)];
        if p_c > 1e-15 {
            return HALF_LN_2PI_E + 0.5 * p_c.ln();
        }
    }
    ENTROPY_FLOOR
}

#[inline(always)]
pub fn calculate_planar_velocity_entropy(view: &GeomorphicStateView) -> f64 {
    if let Some((_, sub_p)) = CovariancePartition::Velocity
        .extract_sub_view(&view.cell.x, &view.cell.p, &view.schema)
    {
        let det = sub_p[(0, 0)] * sub_p[(1, 1)] - sub_p[(0, 1)] * sub_p[(1, 0)];
        if det > 1e-15 {
            return (2.0 * HALF_LN_2PI_E) + 0.5 * det.ln();
        }
    }
    ENTROPY_FLOOR
}

// SPECTRAL & ERROR ELLIPSE BOUNDS

#[inline(always)]
pub fn calculate_max_spectral_tier_uncertainty(view: &GeomorphicStateView, order: usize) -> f64 {
    if let Some((_, sub_p)) = (CovariancePartition::Total { order })
        .extract_sub_view(&view.cell.x, &view.cell.p, &view.schema) 
    {
        let dim = sub_p.nrows();
        let ws = &mut *view.ws.borrow_mut();
        ws.scratch_mat.view_mut((0, 0), (dim, dim)).copy_from(&sub_p);

        if let Ok(max_eig) = InPlaceSymmetricEigen::max_eigenvalue(&mut ws.scratch_mat, dim) {
            return max_eig;
        }
    }
    0.0
}

#[inline(always)]
pub fn calculate_max_spectral_velocity_uncertainty(view: &GeomorphicStateView) -> f64 {
    if let Some((_, sub_p)) = CovariancePartition::Velocity
        .extract_sub_view(&view.cell.x, &view.cell.p, &view.schema)
    {
        let mat2 = Matrix2::new(sub_p[(0, 0)], sub_p[(0, 1)], sub_p[(1, 0)], sub_p[(1, 1)]);
        return mat2.symmetric_eigen().eigenvalues.max();
    }
    0.0
}

#[inline(always)]
pub fn calculate_error_ellipse_azimuth(view: &GeomorphicStateView) -> f64 {
    if let Some((vx_idx, _)) = view.schema.get_translation_velocity_indices() {
        let p_xx = view.cell.p[(vx_idx, vx_idx)];
        let p_yy = view.cell.p[(vx_idx + 1, vx_idx + 1)];
        let p_xy = view.cell.p[(vx_idx, vx_idx + 1)];

        let theta_rad = 0.5 * (2.0 * p_xy).atan2(p_xx - p_yy);
        return (450.0 - theta_rad.to_degrees()).rem_euclid(360.0);
    }
    0.0
}

#[inline(always)]
pub fn calculate_velocity_coherence(view: &GeomorphicStateView) -> f64 {
    if let Some((vx_idx, _)) = view.schema.get_translation_velocity_indices() {
        let p_xx = view.cell.p[(vx_idx, vx_idx)];
        let p_yy = view.cell.p[(vx_idx + 1, vx_idx + 1)];
        let p_xy = view.cell.p[(vx_idx, vx_idx + 1)];

        if p_xx > 1e-12 && p_yy > 1e-12 {
            return p_xy.abs() / (p_xx * p_yy).sqrt();
        }
    }
    0.0
}

// MUTUAL INFORMATION & COUPLING DIAGNOSTICS

/// ## Intercept-to-Shape Mutual Information: `MI = h(C) + h(S) - h(T)`
#[inline(always)]
pub fn calculate_constant_to_shape_cross_talk(view: &GeomorphicStateView, order: usize) -> f64 {
    let h_c = calculate_constant_tier_entropy(view, order);
    let h_s = calculate_shape_tier_entropy(view, order);
    let h_t = calculate_total_tier_entropy(view, order);

    if h_c <= ENTROPY_FLOOR || h_s <= ENTROPY_FLOOR || h_t <= ENTROPY_FLOOR {
        return 0.0;
    }
    (h_c + h_s - h_t).max(0.0)
}

/// Computes Shannon differential entropy of the joint `(vx, vy) U Shape(order)` covariance block
/// (`(S + 1) × (S + 1)`) for arbitrary kinematic orders with zero heap allocations.
pub fn calculate_joint_velocity_shape_entropy(view: &GeomorphicStateView, order: usize) -> f64 {
    let schema = &view.schema;
    let Some((vx_idx, _)) = schema.get_translation_velocity_indices() else {
        return ENTROPY_FLOOR;
    };
    let Some((shape_start, shape_len)) = (CovariancePartition::Shape { order }).resolve_block_bounds(schema) else {
        return ENTROPY_FLOOR;
    };

    let joint_dim = shape_len + 2;
    let ws = &mut *view.ws.borrow_mut();
    if ws.scratch_mat.nrows() < joint_dim || ws.scratch_mat.ncols() < joint_dim {
        return ENTROPY_FLOOR;
    }
    view.ensure_pure_frame_in_workspace(ws);

    let p = &ws.frame_p;
    let mut sub = ws.scratch_mat.view_mut((0, 0), (joint_dim, joint_dim));

    // Top-left (shape_len × shape_len): Shape(order) covariance block
    sub.view_mut((0, 0), (shape_len, shape_len))
        .copy_from(&p.view((shape_start, shape_start), (shape_len, shape_len)));

    // Bottom-right (2 × 2): Velocity covariance block
    sub.view_mut((shape_len, shape_len), (2, 2))
        .copy_from(&p.view((vx_idx, vx_idx), (2, 2)));

    // Top-right & Bottom-left: Cross-covariance blocks between Shape(order) and Velocity
    let cross_sv = p.view((shape_start, vx_idx), (shape_len, 2));
    sub.view_mut((0, shape_len), (shape_len, 2)).copy_from(&cross_sv);
    sub.view_mut((shape_len, 0), (2, shape_len)).copy_from(&cross_sv.transpose());

    let ln_det_floor = (joint_dim as f64) * LN_DET_FLOOR;
    if let Ok(ln_det) = InPlaceDeterminant::log_abs_determinant(&mut ws.scratch_mat, &mut ws.pivots, joint_dim) {
        if ln_det > ln_det_floor {
            return (joint_dim as f64) * HALF_LN_2PI_E + 0.5 * ln_det;
        }
    }

    ENTROPY_FLOOR
}

/// ## Velocity-Shape Mutual Information: `MI = h(V) + h(S_1) - h(T_1)`
#[inline(always)]
pub fn calculate_advection_to_shape_cross_talk(view: &GeomorphicStateView) -> f64 {
    let h_v = calculate_planar_velocity_entropy(view);
    let h_s = calculate_shape_tier_entropy(view, 1);
    let h_joint = calculate_joint_velocity_shape_entropy(view, 1);

    if h_v <= ENTROPY_FLOOR || h_s <= ENTROPY_FLOOR || h_joint <= ENTROPY_FLOOR {
        return 0.0;
    }
    (h_v + h_s - h_joint).max(0.0)
}

/// ## Normalized Parameter Cross-Talk Coupling Ratio ([0.0, 1.0])
/// Evaluates the ratio of off-diagonal covariance energy to total sub-block Frobenius norm
/// across the target parameter tier, isolating structural cross-talk independent of scale.
#[inline(always)]
pub fn calculate_intra_tier_coupling_norm(view: &GeomorphicStateView, order: usize) -> f64 {
    let subset = CovariancePartition::Total { order };

    if let Some((_, sub_p)) = subset.extract_sub_view(&view.cell.x, &view.cell.p, &view.schema) {
        let total_norm = sub_p.norm();
        if total_norm <= 1e-12 {
            return 0.0;
        }

        let dim = sub_p.nrows();
        let mut off_diag_sq = 0.0;
        for r in 0..dim {
            for c in 0..dim {
                if r != c {
                    let val = sub_p[(r, c)];
                    off_diag_sq += val * val;
                }
            }
        }
        return off_diag_sq.sqrt() / total_norm;
    }
    0.0
}

/// ## Advection-to-Deformation Leakage Index
/// Quantifies the volume of unresolvable cross-talk leaking between horizontal translation 
/// vectors (vx, vy) and internal material shape morphing components (dot_r, dot_s, dot_t).
#[inline(always)]
pub fn calculate_advection_leakage_index(view: &GeomorphicStateView) -> f64 {
    let shape_partition = CovariancePartition::Shape { order: 1 };
    let velocity_partition = CovariancePartition::Velocity;

    let p_shape = shape_partition.extract_sub_view(&view.cell.x, &view.cell.p, &view.schema).map(|(_, p)| p);
    let p_vel = velocity_partition.extract_sub_view(&view.cell.x, &view.cell.p, &view.schema).map(|(_, p)| p);

    if let (Some(sub_shape), Some(sub_vel)) = (p_shape, p_vel) {
        let n_shape = sub_shape.nrows();
        let n_vel = sub_vel.nrows();
        
        if let Some((shape_start, _)) = shape_partition.resolve_block_bounds(&view.schema) {
            if let Some((vel_start, _)) = velocity_partition.resolve_block_bounds(&view.schema) {
                let mut cross_norm_sq = 0.0;
                
                // Evaluate off-diagonal Frobenius norm
                for r in 0..n_vel {
                    for c in 0..n_shape {
                        let val = view.cell.p[(vel_start + r, shape_start + c)];
                        cross_norm_sq += val * val;
                    }
                }
                
                let norm_shape = sub_shape.norm();
                let norm_vel = sub_vel.norm();
                let denominator = norm_shape * norm_vel;
                
                if denominator > 1e-12 {
                    return cross_norm_sq.sqrt() / denominator;
                }
            }
        }
    }
    0.0
}

/// ## Vertical Displacement Uncertainty (`1sigma` Vertical Error in `L`)
///
/// Evaluates the 1-standard-deviation uncertainty (`dt * sigma_vz`) of the vertical
/// displacement at the cell center, accounting for full Eulerian Jacobian error
/// propagation when `frame == ReferenceFrame::Eulerian` and advection is active.
#[inline(always)]
pub fn calculate_vertical_displacement_uncertainty(
    view: &GeomorphicStateView,
    frame: ReferenceFrame,
) -> f64 {
    if view.schema.kinematic_order == 0 {
        return 0.0;
    }

    let variance_rate = if frame == ReferenceFrame::Eulerian && view.schema.translation {
        let (_, var) = view.schema.evaluate_eulerian_rate_with_variance(
            &view.cell.x,
            &view.cell.p,
            0,
            0,
            1,
        );
        var
    } else if let Some((_, idx, scale)) = view.schema.evaluate_derivative_term(&view.cell.x, 0, 0, 1) {
        scale * scale * view.cell.p[(idx, idx)]
    } else {
        0.0
    };

    if variance_rate > 0.0 {
        view.dt * variance_rate.sqrt()
    } else {
        0.0
    }
}

/// ## Volumetric Displacement Uncertainty (`1sigma` Volume Error in `L^3`)
///
/// Computes exact first-principles Jacobian error propagation `sqrt(J^T * P * J)`
/// over the cell footprint `[-omega_x, omega_x] x [-omega_y, omega_y]` across all
/// active kinematic orders `1..=K`, expanding `(D/Dt - v . grad)^k` for all `k >= 1`
/// when `frame == ReferenceFrame::Eulerian` and advection is active.
#[inline]
pub fn calculate_volumetric_displacement_uncertainty(
    view: &GeomorphicStateView,
    frame: ReferenceFrame,
) -> f64 {
    let omega_x = 0.5 * view.pixel_scale_x;
    let omega_y = 0.5 * view.pixel_scale_y;
    let poly_order = view.schema.polynomial_order;
    let kin_order = view.schema.kinematic_order;

    if kin_order == 0 {
        return 0.0;
    }

    let ws = &mut *view.ws.borrow_mut();
    let total_dim = view.schema.calculate_total_state_dimension();
    let mut j_vec = ws.jacobian_vec.rows_mut(0, total_dim);
    j_vec.fill(0.0);

    let unwind_advection = frame == ReferenceFrame::Eulerian && view.schema.translation;
    let mut dt_pow_over_fact = 1.0;

    for k in 1..=kin_order {
        dt_pow_over_fact *= view.dt / (k as f64);

        let mut m = 0;
        let mut pow_wx = omega_x;
        let wx_sq = omega_x * omega_x;

        while 2 * m <= poly_order {
            let mut n = 0;
            let mut pow_wy = omega_y;
            let wy_sq = omega_y * omega_y;

            while 2 * m + 2 * n <= poly_order {
                let coeff_weight = dt_pow_over_fact
                    * (4.0 * pow_wx * pow_wy)
                    / (((2 * m + 1) * (2 * n + 1)) as f64);

                if unwind_advection {
                    let deriv_weight = coeff_weight
                        / (SurfaceModelSchema::factorial(2 * m)
                            * SurfaceModelSchema::factorial(2 * n));
                    view.schema.accumulate_eulerian_rate_sensitivities(
                        &view.cell.x,
                        2 * m,
                        2 * n,
                        k,

                        |idx, s| j_vec[idx] += deriv_weight * s,
                    );
                } else if let Some((_, idx, _)) =
                    view.schema.evaluate_derivative_term(&view.cell.x, 2 * m, 2 * n, k)
                {
                    j_vec[idx] += coeff_weight;
                }

                n += 1;
                pow_wy *= wy_sq;
            }

            m += 1;
            pow_wx *= wx_sq;
        }
    }

    let mut p_times_j = ws.scratch_vec.rows_mut(0, total_dim);
    p_times_j.gemv(1.0, &view.cell.p, &j_vec, 0.0);

    let variance = j_vec.dot(&p_times_j);
    if variance > 0.0 {
        variance.sqrt()
    } else {
        0.0
    }
}
