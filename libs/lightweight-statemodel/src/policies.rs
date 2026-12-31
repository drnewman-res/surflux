use crate::linear_algebra::{InPlaceGemm, InPlaceLUP};
use crate::state_models::LightweightStateModel;
use crate::system_models::SystemModel;
use crate::workspace::FilterWorkspace;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimationPolicy {
    pub robust: bool,
    pub k0: f64,
    pub adaptive: bool,
    pub c0: f64,
    pub c1: Option<f64>,
    pub init_p_diag: f64,
    pub wls_anchored: bool,
    pub fim_reset: bool,
}

impl Default for EstimationPolicy {
    fn default() -> Self {
        Self {
            robust: false,
            k0: 2.0,
            adaptive: false,
            c0: 1.0,
            c1: None,
            init_p_diag: 10.0,
            wls_anchored: false,
            fim_reset: false,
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

impl EstimationPolicy {
    /// Computes fading factor alpha in [0, 1] from the standardized discrepancy statistic.
    #[inline]
    pub fn compute_fading_alpha(&self, discrepancy_index: f64) -> f64 {
        if discrepancy_index <= self.c0 {
            return 1.0;
        }

        match self.c1 {
            Some(upper_limit) => {
                if discrepancy_index >= upper_limit {
                    0.0
                } else {
                    let span = upper_limit - self.c0;
                    ((upper_limit - discrepancy_index) / span).clamp(0.0, 1.0)
                }
            }
            None => {
                let ratio = self.c0 / discrepancy_index;
                (ratio * ratio).clamp(0.0, 1.0)
            }
        }
    }

    /// Applies adaptive covariance inflation according to the active policy mode.
    #[inline]
    pub fn apply_covariance_fade(
        &self,
        model: &mut LightweightStateModel,
        ws: &FilterWorkspace,
        alpha: f64,
        n_spatial: usize,
        obs_layer: usize,
        exclude_trailing_vel: bool,
    ) {
        if alpha >= 1.0 || alpha <= 0.0 {
            return;
        }

        let total_dim = model.x.len();
        let obs_offset = obs_layer * n_spatial;
        let active_dim = if exclude_trailing_vel && total_dim > n_spatial + 2 {
            total_dim - 2
        } else {
            total_dim
        };

        if !self.wls_anchored {
            let inv_alpha = 1.0 / alpha;
            for r in 0..active_dim {
                for c in 0..active_dim {
                    model.p[(r, c)] *= inv_alpha;
                }
            }
            return;
        }

        // Experimental WLS-anchored covariance mix
        let p_wls = ws.solver.p_wls.view((0, 0), (n_spatial, n_spatial));
        let tr_prior = model
            .p
            .view((obs_offset, obs_offset), (n_spatial, n_spatial))
            .trace();
        let tr_wls = p_wls.trace();
        let one_minus_alpha = 1.0 - alpha;

        for r in 0..n_spatial {
            for c in 0..n_spatial {
                model.p[(obs_offset + r, obs_offset + c)] =
                    alpha * model.p[(obs_offset + r, obs_offset + c)]
                        + one_minus_alpha * p_wls[(r, c)];
            }
        }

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

    /// Reconstructs covariance P after catastrophic divergence using either FIM or FF^T.
    pub fn reset_divergent_covariance<SM: SystemModel>(
        &self,
        model: &mut LightweightStateModel,
        system: &SM,
        ws: &mut FilterWorkspace,
        sensor_error_z: f64,
        active_dim: usize,
        dt: f64,
    ) {
        let total_dim = system.total_state_dimension();
        let n_spatial = system.observable_spatial_dimension();
        model.p.fill(0.0);

        if self.fim_reset
            && self.try_fim_covariance_reset(model, system, ws, sensor_error_z, active_dim, n_spatial, total_dim)
        {
            return;
        }

        // F * F^T
        if dt.abs() > 1e-12 && system.populate_transition_matrix(dt, &mut ws.solver.transition_matrix).is_ok() {
            let f_view = ws.solver.transition_matrix.view((0, 0), (total_dim, total_dim));
            InPlaceGemm::gemm_bt_sym(&mut model.p, 1.0, &f_view, &f_view, 0.0);
        } else {
            for i in 0..total_dim {
                model.p[(i, i)] = self.init_p_diag;
            }
        }
        system.clear_prior_diagonals(model);
    }

    fn try_fim_covariance_reset<SM: SystemModel>(
        &self,
        model: &mut LightweightStateModel,
        system: &SM,
        ws: &mut FilterWorkspace,
        sensor_error_z: f64,
        active_dim: usize,
        n_spatial: usize,
        total_dim: usize,
    ) -> bool {
        let err_z_sq = sensor_error_z * sensor_error_z;

        ws.obs.h.transpose_to(&mut ws.update.p_ht);
        let h_active_view = ws.obs.h.view((0, 0), (active_dim, ws.obs.h.ncols()));
        let x_design = h_active_view.columns(0, n_spatial);
        let xt_design = ws.update.p_ht.view((0, 0), (n_spatial, active_dim));

        ws.solver.matrix_a.fill(0.0);
        InPlaceGemm::gemm(
            &mut ws.solver.matrix_a.view_mut((0, 0), (n_spatial, n_spatial)),
            1.0,
            &xt_design,
            &x_design,
            0.0,
        );

        for i in n_spatial..total_dim {
            ws.solver.matrix_a[(i, i)] = 1.0;
        }

        ws.solver.state_dim_scratch.fill_with_identity();
        ws.solver
            .lu_state
            .view_mut((0, 0), (total_dim, total_dim))
            .copy_from(&ws.solver.matrix_a);

        if InPlaceLUP::factorize(&mut ws.solver.lu_state, &mut ws.solver.lu_pivots, total_dim)
            .is_err()
        {
            return false;
        }

        let mut identity_block = ws
            .solver
            .state_dim_scratch
            .view_mut((0, 0), (total_dim, total_dim));
        InPlaceLUP::solve_matrix(
            &ws.solver.lu_state,
            &mut ws.solver.lu_pivots,
            total_dim,
            &mut identity_block,
        );

        let geometric_uncertainty = identity_block
            .view((0, 0), (n_spatial, n_spatial))
            .trace()
            / n_spatial as f64;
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
            model.p[(i, i)] = self.init_p_diag;
        }
        system.clear_prior_diagonals(model);
        true
    }
}
