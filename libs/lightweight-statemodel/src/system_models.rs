use nalgebra::{DMatrix, DVector};
use thiserror::Error;

use crate::{LightweightStateModel, FilterWorkspace, FilterError};
use crate::observation_models::{ApertureMode, DualApertureWindow};
use crate::linear_algebra::InPlaceGemm;

#[derive(Error, Debug, PartialEq, Clone, Copy)]
pub enum SystemModelError {
    #[error("Invalid time delta (dt = {dt}): Time must move strictly forward")]
    InvalidTimeDelta { dt: f64 },
    #[error("General mathematical configuration or state boundary failure")]
    CalculationFailure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum TimeScale {
    Seconds = 0,
    Minutes = 1,
    Hours = 2,
    #[default]
    Days = 3,
    Weeks = 4,
    Years = 5,
}

impl TimeScale {
    const VARIANTS: [Self; 6] = [
        Self::Seconds,
        Self::Minutes,
        Self::Hours,
        Self::Days,
        Self::Weeks,
        Self::Years,
    ];

    #[inline(always)]
    pub fn to_time_scale_code(&self) -> u8 {
        *self as u8
    }

    #[inline(always)]
    pub fn from_time_scale_code(code: u8) -> Self {
        Self::VARIANTS.get(code as usize).copied().unwrap_or(Self::Days)
    }
    
    /// Returns the divisor needed to convert raw physical elapsed seconds 
    /// into the requested model processing time frame units.
    #[inline(always)]
    pub fn seconds_per_unit(&self) -> f64 {
        match self {
            TimeScale::Seconds => 1.0,
            TimeScale::Minutes => 60.0,
            TimeScale::Hours   => 3600.0,
            TimeScale::Days    => 86400.0,
            TimeScale::Weeks   => 604800.0,
            TimeScale::Years   => 31536000.0, // Standard 365-day year model
        }
    }

    /// Computes the processed time step delta (dt) from two raw Unix timestamps.
    #[inline(always)]
    pub fn calculate_dt(&self, current_seconds: i64, historical_seconds: i64) -> f64 {
        let elapsed_seconds = current_seconds - historical_seconds;
        (elapsed_seconds as f64) / self.seconds_per_unit()
    }
}

/// # SurfaceModelSchema
///
/// Renamed from Kinematic Surface Schema in v0.1.1
/// Coordinates spatial polynomial definitions and temporal kinematic layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceModelSchema {
    pub polynomial_order: usize,
    pub kinematic_order: usize,
    pub translation: bool,
    pub time_scale: TimeScale,
}

impl SurfaceModelSchema {
    pub fn new(polynomial_order: usize, kinematic_order: usize, translation: bool, time_scale: TimeScale) -> Self {
        Self {
            polynomial_order,
            kinematic_order,
            translation,
            time_scale
        }
    }

    /// Guarantees memory safety by returning the exact index locations 
    /// of the horizontal translation velocity components (v_x, v_y) inside the state vector.
    #[inline]
    pub fn get_translation_velocity_indices(&self) -> Option<(usize, usize)> {
        if !self.translation {
            return None;
        }
        
        // Base dimension = Spatial terms * Kinematic layers
        let spatial_terms = self.calculate_spatial_terms_count();
        let kinematic_layers = self.kinematic_order + 1;
        let base_dimension = spatial_terms * kinematic_layers;
        
        // The translation components are appended right after the base dimension block
        let vx_idx = base_dimension;
        let vy_idx = base_dimension + 1;
        
        Some((vx_idx, vy_idx))
    }

    pub fn calculate_spatial_terms_count(&self) -> usize {
        match self.polynomial_order {
            0 => 1, // Static flat tracking (Height component only)
            1 => 3, // Linear tilted surface tracking (1, x, y)
            2 => 6, // Bi-quadratic surface tracking (1, x, y, x^2, xy, y^2)
            3 => 10,// Bi-cubic surface tracking (...)
            _ => ((self.polynomial_order + 1) * (self.polynomial_order + 2)) / 2,
        }
    }

    pub fn calculate_total_state_dimension(&self) -> usize {
        let spatial_terms = self.calculate_spatial_terms_count();
        let kinematic_layers = self.kinematic_order + 1;
        let base_dimension = spatial_terms * kinematic_layers;
        
        if self.translation {
            base_dimension + 2
        } else {
            base_dimension
        }
    }

    #[inline]
    pub fn calculate_basis_coefficient(&self, term_idx: usize, dx: f64, dy: f64) -> f64 {
        if term_idx == 0 { return 1.0; }

        let val = 8 * term_idx + 1;
        let mut s = (val as f64).sqrt() as usize;
        if s * s > val { s -= 1; } 

        let d = (s - 1) / 2;
        let terms_before = (d * (d + 1)) / 2;
        let q = term_idx - terms_before;
        let p = d - q;

        let x_pow = match p {
            0 => 1.0,
            1 => dx,
            2 => dx * dx,
            3 => dx * dx * dx,
            _ => dx.powi(p as i32),
        };

        let y_pow = match q {
            0 => 1.0,
            1 => dy,
            2 => dy * dy,
            3 => dy * dy * dy,
            _ => dy.powi(q as i32),
        };

        x_pow * y_pow
    }

    #[inline(always)]
    pub fn factorial(n: usize) -> f64 {
        const FACTORIAL_LUT: [f64; 8] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0];
        if n < 8 {
            FACTORIAL_LUT[n]
        } else {
            (1..=n).product::<usize>() as f64
        }
    }

    #[inline(always)]
    pub fn binomial(n: usize, k: usize) -> f64 {
        if k > n {
            return 0.0;
        }
        let k = k.min(n - k);
        let mut res = 1.0;
        for i in 0..k {
            res *= (n - i) as f64 / (i + 1) as f64;
        }
        res
    }

    /// Populates spatial rows 0..n_spatial of j_mat and out_x for a coordinate shift
    /// (direction_sign * vx * dt, direction_sign * vy * dt).
    #[inline]
    fn populate_spatial_shift_block(
        &self,
        x: &DVector<f64>,
        dt: f64,
        direction_sign: f64,
        out_x: &mut DVector<f64>,
        j_mat: &mut DMatrix<f64>,
    ) {
        let Some((vx_idx, vy_idx)) = self.get_translation_velocity_indices() else {
            return;
        };
        let n_spatial = self.calculate_spatial_terms_count();
        let shift_x = direction_sign * x[vx_idx] * dt;
        let shift_y = direction_sign * x[vy_idx] * dt;
        let dshift_dv = direction_sign * dt;

        for target_idx in 0..n_spatial {
            let Some((ta, tb)) = self.unroll_exponents_for_term(target_idx) else {
                continue;
            };
            let mut shifted_val = 0.0;
            let mut df_dvx = 0.0;
            let mut df_dvy = 0.0;

            for src_idx in 0..n_spatial {
                let Some((sa, sb)) = self.unroll_exponents_for_term(src_idx) else {
                    continue;
                };
                if sa < ta || sb < tb {
                    continue;
                }
                let rem_a = sa - ta;
                let rem_b = sb - tb;
                let binom_prod = Self::binomial(sa, ta) * Self::binomial(sb, tb);

                let dx_pow = if rem_a == 0 { 1.0 } else { shift_x.powi(rem_a as i32) };
                let dy_pow = if rem_b == 0 { 1.0 } else { shift_y.powi(rem_b as i32) };
                let coeff = binom_prod * dx_pow * dy_pow;

                j_mat[(target_idx, src_idx)] = coeff;
                shifted_val += coeff * x[src_idx];

                if rem_a >= 1 {
                    let d_dx = (rem_a as f64)
                        * (if rem_a == 1 { 1.0 } else { shift_x.powi((rem_a - 1) as i32) });
                    df_dvx += binom_prod * d_dx * dy_pow * dshift_dv * x[src_idx];
                }
                if rem_b >= 1 {
                    let d_dy = (rem_b as f64)
                        * (if rem_b == 1 { 1.0 } else { shift_y.powi((rem_b - 1) as i32) });
                    df_dvy += binom_prod * dx_pow * d_dy * dshift_dv * x[src_idx];
                }
            }

            out_x[target_idx] = shifted_val;
            j_mat[(target_idx, vx_idx)] += df_dvx;
            j_mat[(target_idx, vy_idx)] += df_dvy;
        }
    }

    /// Evaluates the Eulerian physical derivative d^(a+b+layer) z / (dx^a dy^b dt^layer)
    /// by expanding (D/Dt - v . grad)^layer and invokes on_sensitivity(state_idx, d_deriv_dx_i)
    /// for every non-zero sensitivity entry.
    #[inline]
    pub fn accumulate_eulerian_rate_sensitivities<F>(
        &self,
        x: &DVector<f64>,
        a: usize,
        b: usize,
        layer: usize,
        mut on_sensitivity: F,
    ) -> f64
    where
        F: FnMut(usize, f64),
    {
        let Some((vx_idx, vy_idx)) = self.get_translation_velocity_indices() else {
            return self
                .evaluate_derivative_term(x, a, b, layer)
                .map(|(v, idx, s)| {
                    on_sensitivity(idx, s);
                    v
                })
                .unwrap_or(0.0);
        };

        let vx = x[vx_idx];
        let vy = x[vy_idx];
        let mut eulerian_deriv = 0.0;

        for j in 0..=layer {
            let m = layer - j;
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            let binom_kj = Self::binomial(layer, j);

            for r in 0..=j {
                let u = a + (j - r);
                let w = b + r;
                let Some((deriv_val, coeff_idx, deriv_scale)) =
                    self.evaluate_derivative_term(x, u, w, m)
                else {
                    continue;
                };

                let base_weight = sign * binom_kj * Self::binomial(j, r);
                let pow_x = j - r;
                let pow_y = r;
                let vx_pow = if pow_x == 0 { 1.0 } else { vx.powi(pow_x as i32) };
                let vy_pow = if pow_y == 0 { 1.0 } else { vy.powi(pow_y as i32) };
                let v_monomial = vx_pow * vy_pow;

                eulerian_deriv += base_weight * v_monomial * deriv_val;
                on_sensitivity(coeff_idx, base_weight * v_monomial * deriv_scale);

                if pow_x >= 1 {
                    let dvx = (pow_x as f64)
                        * (if pow_x == 1 { 1.0 } else { vx.powi((pow_x - 1) as i32) })
                        * vy_pow;
                    on_sensitivity(vx_idx, base_weight * dvx * deriv_val);
                }
                if pow_y >= 1 {
                    let dvy = (pow_y as f64)
                        * vx_pow
                        * (if pow_y == 1 { 1.0 } else { vy.powi((pow_y - 1) as i32) });
                    on_sensitivity(vy_idx, base_weight * dvy * deriv_val);
                }
            }
        }

        eulerian_deriv
    }
    
    /// Computes the analytical partial derivative (dz/dx) at a coordinate 
    /// for any arbitrary polynomial order by tracking term exponents.
    #[inline]
    pub fn evaluate_analytical_gradient_x(&self, model_x: &DVector<f64>, dx: f64, dy: f64) -> f64 {
        let n_spatial = self.calculate_spatial_terms_count();
        let mut grad_x = 0.0;

        // Index 0 is a constant (height baseline), its derivative is always 0.0
        for term_idx in 1..n_spatial {
            let val = 8 * term_idx + 1;
            let mut s = (val as f64).sqrt() as usize;
            if s * s > val { s -= 1; } 

            let d = (s - 1) / 2;
            let terms_before = (d * (d + 1)) / 2;
            let q = term_idx - terms_before;
            let p = d - q; // Exponent degree of 'x'

            if p > 0 {
                // Power Rule -> d/dx(x^p) = p * x^(p-1)
                let x_pow = match p - 1 {
                    0 => 1.0,
                    1 => dx,
                    2 => dx * dx,
                    3 => dx * dx * dx,
                    _ => dx.powi((p - 1) as i32),
                };

                let y_pow = match q {
                    0 => 1.0,
                    1 => dy,
                    2 => dy * dy,
                    3 => dy * dy * dy,
                    _ => dy.powi(q as i32),
                };

                grad_x += model_x[term_idx] * (p as f64) * x_pow * y_pow;
            }
        }
        grad_x
    }

    /// Computes the analytical partial derivative (dz/dy) at a coordinate 
    /// for any arbitrary polynomial order by tracking term exponents.
    #[inline]
    pub fn evaluate_analytical_gradient_y(&self, model_x: &DVector<f64>, dx: f64, dy: f64) -> f64 {
        let n_spatial = self.calculate_spatial_terms_count();
        let mut grad_y = 0.0;

        for term_idx in 1..n_spatial {
            let val = 8 * term_idx + 1;
            let mut s = (val as f64).sqrt() as usize;
            if s * s > val { s -= 1; } 

            let d = (s - 1) / 2;
            let terms_before = (d * (d + 1)) / 2;
            let q = term_idx - terms_before; // Exponent degree of 'y'
            let p = d - q;

            if q > 0 {
                // Power Rule -> d/dy(y^q) = q * y^(q-1)
                let x_pow = match p {
                    0 => 1.0,
                    1 => dx,
                    2 => dx * dx,
                    3 => dx * dx * dx,
                    _ => dx.powi(p as i32),
                };

                let y_pow = match q - 1 {
                    0 => 1.0,
                    1 => dy,
                    2 => dy * dy,
                    3 => dy * dy * dy,
                    _ => dy.powi((q - 1) as i32),
                };

                grad_y += model_x[term_idx] * (q as f64) * x_pow * y_pow;
            }
        }
        grad_y
    }

    /// Converts a flat 1D spatial term index back into its respective 2D 
    /// polynomial powers (p, q). Returns None for trailing translation terms.
    #[inline(always)]
    pub fn unroll_exponents_for_term(&self, term_idx: usize) -> Option<(usize, usize)> {
        // If translation is enabled, ensure this term index
        // belongs to the polynomial blocks, not the advection indices.
        let spatial_terms = self.calculate_spatial_terms_count();
        if term_idx >= spatial_terms {
            return None; 
        }

        if term_idx == 0 { 
            return Some((0, 0)); 
        }

        let val = 8 * term_idx + 1;
        let mut s = (val as f64).sqrt() as usize;
        if s * s > val { s -= 1; } 

        let d = (s - 1) / 2;
        let terms_before = (d * (d + 1)) / 2;
        let q = term_idx - terms_before;
        let p = d - q;

        Some((p, q))
    }

    /// Computes the exact unrolled 1D state vector index for any specific 
    /// spatial term index and temporal kinematic layer block stride.
    #[inline(always)]
    pub fn coordinate_state_index(&self, term_idx: usize, kinematic_layer: usize) -> Option<usize> {
        if kinematic_layer > self.kinematic_order {
            return None; 
        }
        
        // Ensure the requested spatial term fits within the polynomial bounds
        let spatial_terms = self.calculate_spatial_terms_count();
        if term_idx >= spatial_terms {
            return None;
        }
        
        Some((kinematic_layer * spatial_terms) + term_idx)
    }

    /// Evaluates a scaled partial derivative (d^(p+q) / dx^p dy^q) on a specific kinematic layer
    /// along with its state vector index and factorial scale (value, state_idx, factorial_scale).
    #[inline(always)]
    pub fn evaluate_derivative_term(
        &self,
        x: &nalgebra::DVector<f64>,
        x_deriv: usize,
        y_deriv: usize,
        layer: usize,
    ) -> Option<(f64, usize, f64)> {
        let n_spatial = self.calculate_spatial_terms_count();

        for term_idx in 0..n_spatial {
            if let Some((p, q)) = self.unroll_exponents_for_term(term_idx) {
                if p == x_deriv && q == y_deriv {
                    let scale = Self::factorial(p) * Self::factorial(q);

                    if let Some(state_idx) = self.coordinate_state_index(term_idx, layer) {
                        let raw_coef = x.get(state_idx).copied().unwrap_or(0.0);
                        return Some((raw_coef * scale, state_idx, scale));
                    }
                }
            }
        }
        None
    }

    /// Evaluates a spatial partial derivative (d^(x_deriv+y_deriv) / dx^x_deriv dy^y_deriv)
    /// in the single-epoch Lagrangian parcel frame from an Eulerian-anchored state vector
    /// by applying the exact forward binomial shift (vx * dt, vy * dt).
    #[inline]
    pub fn evaluate_lagrangian_spatial_derivative(
        &self,
        x_eulerian: &nalgebra::DVector<f64>,
        x_deriv: usize,
        y_deriv: usize,
        dt: f64,
    ) -> f64 {
        let Some((base_val, _, target_scale)) =
            self.evaluate_derivative_term(x_eulerian, x_deriv, y_deriv, 0)
        else {
            return 0.0;
        };

        if !self.translation || dt == 0.0 {
            return base_val;
        }

        let Some((vx_idx, vy_idx)) = self.get_translation_velocity_indices() else {
            return base_val;
        };

        let dx = x_eulerian.get(vx_idx).copied().unwrap_or(0.0) * dt;
        let dy = x_eulerian.get(vy_idx).copied().unwrap_or(0.0) * dt;

        let binomial = |n: usize, k: usize| -> f64 {
            if k > n { return 0.0; }
            let mut res = 1.0;
            for i in 0..k {
                res *= (n - i) as f64 / (i + 1) as f64;
            }
            res
        };

        let n_spatial = self.calculate_spatial_terms_count();
        let mut c_lag_raw = 0.0;

        for source_idx in 0..n_spatial {
            if let Some((m, n)) = self.unroll_exponents_for_term(source_idx) {
                if x_deriv <= m && y_deriv <= n {
                    let k_x = m - x_deriv;
                    let k_y = n - y_deriv;
                    let factor = binomial(m, x_deriv)
                        * binomial(n, y_deriv)
                        * dx.powi(k_x as i32)
                        * dy.powi(k_y as i32);
                    c_lag_raw += factor * x_eulerian.get(source_idx).copied().unwrap_or(0.0);
                }
            }
        }

        c_lag_raw * target_scale
    }

    /// Computes (eulerian_value, eulerian_variance) for a kinematic rate term (x_deriv, y_deriv, layer)
    /// by expanding the convective operator (D/Dt - v . grad)^layer for constant translation
    /// velocity (vx, vy), and propagating covariance via the sparse Jacobian row J * P * J^T.
    #[inline]
    pub fn evaluate_eulerian_rate_with_variance(
        &self,
        x: &nalgebra::DVector<f64>,
        p: &nalgebra::DMatrix<f64>,
        x_deriv: usize,
        y_deriv: usize,
        layer: usize,
    ) -> (f64, f64) {
        let Some((lagrangian_val, rate_idx, rate_scale)) =
            self.evaluate_derivative_term(x, x_deriv, y_deriv, layer)
        else {
            return (0.0, 0.0);
        };

        if !self.translation || layer == 0 || self.get_translation_velocity_indices().is_none() {
            let variance = rate_scale * rate_scale * p[(rate_idx, rate_idx)];
            return (lagrangian_val, variance);
        }

        let mut j_entries: [(usize, f64); 32] = [(0, 0.0); 32];
        let mut j_len = 0usize;

        let eulerian_val = self.accumulate_eulerian_rate_sensitivities(
            x,
            x_deriv,
            y_deriv,
            layer,

            |idx, val| {
                if val == 0.0 {
                    return;
                }
                for entry in &mut j_entries[..j_len] {
                    if entry.0 == idx {
                        entry.1 += val;
                        return;
                    }
                }
                debug_assert!(j_len < j_entries.len());
                if j_len < j_entries.len() {
                    j_entries[j_len] = (idx, val);
                    j_len += 1;
                }
            },
        );

        let mut variance = 0.0;
        for a_i in 0..j_len {
            let (idx_a, ja) = j_entries[a_i];
            variance += ja * ja * p[(idx_a, idx_a)];
            for b_i in (a_i + 1)..j_len {
                let (idx_b, jb) = j_entries[b_i];
                variance += 2.0 * ja * jb * p[(idx_a, idx_b)];
            }
        }

        (eulerian_val, variance.max(0.0))
    }

    /// Projects the hybrid posterior (x, p) (spatial = Eulerian, kinematic + velocity = Lagrangian)
    /// into the pure Lagrangian frame (+vx * dt, +vy * dt on spatial rows 0..n_spatial).
    pub fn project_hybrid_to_lagrangian_in_place(
        &self,
        x: &DVector<f64>,
        p: &DMatrix<f64>,
        dt: f64,
        out_x: &mut DVector<f64>,
        out_p: &mut DMatrix<f64>,
        j_mat: &mut DMatrix<f64>,
        tmp_mat: &mut DMatrix<f64>,
    ) {
        out_x.copy_from(x);
        if !self.translation || dt == 0.0 || self.get_translation_velocity_indices().is_none() {
            out_p.copy_from(p);
            return;
        }

        j_mat.fill_with_identity();
        self.populate_spatial_shift_block(x, dt, 1.0, out_x, j_mat);

        InPlaceGemm::gemm(tmp_mat, 1.0, j_mat, p, 0.0);
        InPlaceGemm::gemm_bt_sym(out_p, 1.0, tmp_mat, j_mat, 0.0);
    }

    /// Projects the hybrid posterior (x, p) (spatial = Eulerian, kinematic + velocity = Lagrangian)
    /// into the pure Eulerian frame by expanding (D/Dt - v . grad)^k on kinematic tiers k >= 1
    pub fn project_hybrid_to_eulerian_in_place(
        &self,
        x: &DVector<f64>,
        p: &DMatrix<f64>,
        out_x: &mut DVector<f64>,
        out_p: &mut DMatrix<f64>,
        j_mat: &mut DMatrix<f64>,
        tmp_mat: &mut DMatrix<f64>,
    ) {
        out_x.copy_from(x);
        if !self.translation
            || self.kinematic_order == 0
            || self.get_translation_velocity_indices().is_none()
        {
            out_p.copy_from(p);
            return;
        }

        let n_spatial = self.calculate_spatial_terms_count();
        j_mat.fill_with_identity();

        for layer in 1..=self.kinematic_order {
            for term_idx in 0..n_spatial {
                let Some((a, b)) = self.unroll_exponents_for_term(term_idx) else {
                    continue;
                };
                let Some(row_idx) = self.coordinate_state_index(term_idx, layer) else {
                    continue;
                };
                let target_scale = Self::factorial(a) * Self::factorial(b);

                j_mat[(row_idx, row_idx)] = 0.0;
                let eulerian_deriv = self.accumulate_eulerian_rate_sensitivities(
                    x,
                    a,
                    b,
                    layer,

                    |idx, s| j_mat[(row_idx, idx)] += s / target_scale,
                );

                out_x[row_idx] = eulerian_deriv / target_scale;
            }
        }

        InPlaceGemm::gemm(tmp_mat, 1.0, j_mat, p, 0.0);
        InPlaceGemm::gemm_bt_sym(out_p, 1.0, tmp_mat, j_mat, 0.0);
    }

    /// Internal helper applying a polynomial coordinate shift and propagating
    /// covariance through the full EKF Jacobian F = d(T(x) * x) / dx.
    #[inline]
    fn project_coordinate_shift(
        &self,
        model: &LightweightStateModel,
        shift_jacobian: &mut DMatrix<f64>,
        scratch: &mut DMatrix<f64>,
        dt: f64,
        direction_sign: f64,
        x_out: &mut DVector<f64>,
        p_out: &mut DMatrix<f64>,
    ) -> Result<(), FilterError> {
        x_out.copy_from(&model.x);

        if !self.translation || dt == 0.0 {
            p_out.copy_from(&model.p);
            return Ok(());
        }

        if self.get_translation_velocity_indices().is_none() {
            return Err(FilterError::DimensionMismatch);
        }

        shift_jacobian.fill_with_identity();
        self.populate_spatial_shift_block(
            &model.x,
            dt,
            direction_sign,
            x_out,
            shift_jacobian,
        );

        scratch.fill(0.0);
        InPlaceGemm::gemm(scratch, 1.0, shift_jacobian, &model.p, 0.0);
        InPlaceGemm::gemm_bt_sym(p_out, 1.0, scratch, shift_jacobian, 0.0);

        Ok(())
    }

    /// Accumulates diagonal spatial Taylor truncation covariance Q_trunc onto q_out
    /// using the schema's derivative and state-indexing helpers across all polynomial and kinematic orders.
    #[inline]
    fn accumulate_truncation_noise(
        &self,
        model_x: &DVector<f64>,
        r_inner: f64,
        _dt: f64,
        q_out: &mut DMatrix<f64>,
    ) {
        if r_inner <= 0.0 || self.polynomial_order == 0 {
            return;
        }
        let total_dim = self.calculate_total_state_dimension();
        if q_out.nrows() < total_dim || q_out.ncols() < total_dim {
            return;
        }

        // Frobenius norm of the degree-m (m = P) spatial derivative via schema helpers
        let m = self.polynomial_order;
        let mut tensor_sq_sum = 0.0;
        let mut binom_m_q = 1.0; // C(m, q), starting at q = 0
        for q in 0..=m {
            let p = m - q;
            if let Some((deriv_val, _, _)) = self.evaluate_derivative_term(model_x, p, q, 0) {
                tensor_sq_sum += binom_m_q * deriv_val * deriv_val;
            }
            if q < m {
                binom_m_q *= ((m - q) as f64) / ((q + 1) as f64);
            }
        }

        let tensor_norm = tensor_sq_sum.sqrt();
        if tensor_norm <= 1e-12 {
            return;
        }

        // (P + 1)! denominator from Taylor's Remainder Theorem
        let mut fact = 1.0f64;
        for k in 2..=(m + 1) {
            fact *= k as f64;
        }
        let base_scale = tensor_norm / fact;
        let n_spatial = self.calculate_spatial_terms_count();

        for term_idx in 0..n_spatial {
            if let Some((p, q)) = self.unroll_exponents_for_term(term_idx) {
                let d = (p + q) as i32;
                let sigma = base_scale * r_inner.powi((m as i32) - d);
                q_out[(term_idx, term_idx)] += sigma * sigma;
            }
        }
    }

}

pub trait SystemModel {
    /// Returns the total dimensionality D of the full state vector.
    fn total_state_dimension(&self) -> usize;

    /// Returns the count of directly observable spatial terms used for WLS and adaptive sub-blocks.
    fn observable_spatial_dimension(&self) -> usize;

    /// Builds the dimension-blocked transition matrix F matching the blueprint.
    fn populate_transition_matrix(&self, dt: f64, f_out: &mut DMatrix<f64>) -> Result<(), SystemModelError>;
    
    /// Generates the continuous white noise covariance matrix Q.
    fn populate_process_noise(&self, model_x: &DVector<f64>, r_inner: f64, dt: f64, q_poly: f64, q_velocity: f64, q_out: &mut DMatrix<f64>) -> Result<(), SystemModelError>;

    /// Projects a Lagrangian state and covariance into the fixed Eulerian cell frame
    /// across elapsed time, writing results into `ws.alpha_x_eulerian` and `ws.alpha_p_eulerian`.
    /// Defaults to a direct copy for linear/non-advecting models.
    #[inline]
    fn lagrangian_to_eulerian(
        &self,
        model: &LightweightStateModel,
        ws: &mut FilterWorkspace,
        _dt: f64,
    ) -> Result<(), FilterError> {
        ws.frame.x_eulerian.copy_from(&model.x);
        ws.frame.p_eulerian.copy_from(&model.p);
        Ok(())
    }

    /// Reconstructs the single-epoch Lagrangian state and covariance from a stored Eulerian
    /// state and covariance across elapsed time, writing results into `x_lag_out` and `p_lag_out`.
    /// Defaults to a direct copy for linear/non-advecting models.
    #[inline]
    fn eulerian_to_lagrangian(
        &self,
        model: &LightweightStateModel,
        ws: &mut FilterWorkspace,
        _dt: f64,
        x_lag_out: &mut DVector<f64>,
        p_lag_out: &mut DMatrix<f64>,
    ) -> Result<(), FilterError> {
        let _ = ws;
        x_lag_out.copy_from(&model.x);
        p_lag_out.copy_from(&model.p);
        Ok(())
    }

    /// Optional hook invoked at the start of `predict` to seed time-step-dependent
    /// prior covariances (e.g., 3-sigma aperture velocity bounds) on freshly initialized
    /// or reset cells. Defaults to a no-op for general system models.
    #[inline]
    fn seed_uninitialized_prior(
        &self,
        _model: &mut LightweightStateModel,
        _r_inner: f64,
        _r_outer: f64,
        _dt: f64,
    ) {}
    
    #[inline]
    fn clear_prior_diagonals(&self, _model: &mut LightweightStateModel) {}

}


impl SystemModel for SurfaceModelSchema {
    #[inline(always)]
    fn total_state_dimension(&self) -> usize {
        self.calculate_total_state_dimension()
    }

    #[inline(always)]
    fn observable_spatial_dimension(&self) -> usize {
        self.calculate_spatial_terms_count()
    }
    
    #[inline]
    fn populate_transition_matrix(&self, dt: f64, f_out: &mut DMatrix<f64>) -> Result<(), SystemModelError> {
        let total_dim = self.calculate_total_state_dimension();
        if !(f_out.nrows() >= total_dim && f_out.ncols() >= total_dim) {
            return Err(SystemModelError::CalculationFailure);
        }

        let spatial_terms = self.calculate_spatial_terms_count();
        let max_k = self.kinematic_order;

        let mut f_active = f_out.view_mut((0, 0), (total_dim, total_dim));
        f_active.fill_with_identity();

        if max_k == 0 {
            return Ok(());
        }

        // Carry Taylor coefficient forward incrementally
        let mut coeff = 1.0;
        for d in 1..=max_k {
            coeff *= dt / (d as f64);

            for row_layer in 0..=(max_k - d) {
                let row_base = row_layer * spatial_terms;
                let col_base = (row_layer + d) * spatial_terms;

                for i in 0..spatial_terms {
                    f_active[(row_base + i, col_base + i)] = coeff;
                }
            }
        }

        Ok(())
    }

    #[inline]
    fn populate_process_noise(
        &self,
        model_x: &DVector<f64>,
        r_inner: f64,
        dt: f64,
        q_poly: f64,
        q_velocity: f64,
        q_out: &mut DMatrix<f64>,
    ) -> Result<(), SystemModelError> {
        let total_dim = self.calculate_total_state_dimension();
        if !(q_out.nrows() >= total_dim && q_out.ncols() >= total_dim) {
            return Err(SystemModelError::CalculationFailure);
        }

        let mut q_active = q_out.view_mut((0, 0), (total_dim, total_dim));
        q_active.fill(0.0);

        if q_poly.abs() >= 1e-15 {
            let spatial_terms = self.calculate_spatial_terms_count();
            let max_k = self.kinematic_order;

            // Precompute dt^k / k! on the stack
            let mut stack_terms = [1.0f64; 16];
            let cached_limit = max_k.min(15);
            for k in 1..=cached_limit {
                stack_terms[k] = stack_terms[k - 1] * dt / (k as f64);
            }

            let get_scaled_power = |n: usize| -> f64 {
                if n <= 15 {
                    stack_terms[n]
                } else {
                    let mut val = stack_terms[15];
                    for step in 16..=n {
                        val *= dt / (step as f64);
                    }
                    val
                }
            };

            let base_scale = q_poly * dt;

            for r in 0..=max_k {
                let a = max_k - r;
                let term_a = get_scaled_power(a);
                let r_base = r * spatial_terms;

                // Diagonal block (r == c)
                let diag_entry = base_scale * term_a * term_a / ((2 * a + 1) as f64);
                for i in 0..spatial_terms {
                    q_active[(r_base + i, r_base + i)] = diag_entry;
                }

                // Symmetric off-diagonal blocks (c > r)
                for c in (r + 1)..=max_k {
                    let b = max_k - c;
                    let term_b = get_scaled_power(b);
                    let c_base = c * spatial_terms;

                    let q_entry = base_scale * term_a * term_b / ((a + b + 1) as f64);
                    for i in 0..spatial_terms {
                        q_active[(r_base + i, c_base + i)] = q_entry;
                        q_active[(c_base + i, r_base + i)] = q_entry;
                    }
                }
            }
        }

        // Populate random-walk velocity diffusion (q_velocity * dt) when advection is enabled
        if self.translation && q_velocity.abs() >= 1e-15 {
            let vel_var = q_velocity * dt;
            q_active[(total_dim - 2, total_dim - 2)] = vel_var;
            q_active[(total_dim - 1, total_dim - 1)] = vel_var;
        }

        // Accumulate static spatial Taylor truncation covariance Q_trunc (no-op when r_inner <= 0.0)
        self.accumulate_truncation_noise(model_x, r_inner, dt, q_out);

        Ok(())
    }

    #[inline]
    fn lagrangian_to_eulerian(
        &self,
        model: &LightweightStateModel,
        ws: &mut FilterWorkspace,
        dt: f64,
    ) -> Result<(), FilterError> {
        self.project_coordinate_shift(
            model,
            &mut ws.frame.shift_jacobian,
            &mut ws.solver.state_dim_scratch,
            dt,
            -1.0,
            &mut ws.frame.x_eulerian,
            &mut ws.frame.p_eulerian,
        )
    }

    #[inline]
    fn eulerian_to_lagrangian(
        &self,
        model: &LightweightStateModel,
        ws: &mut FilterWorkspace,
        dt: f64,
        x_lag_out: &mut DVector<f64>,
        p_lag_out: &mut DMatrix<f64>,
    ) -> Result<(), FilterError> {
        self.project_coordinate_shift(
            model,
            &mut ws.frame.shift_jacobian,
            &mut ws.solver.state_dim_scratch,
            dt,
            1.0,
            x_lag_out,
            p_lag_out,
        )
    }

    #[inline]
    fn seed_uninitialized_prior(
        &self,
        model: &mut LightweightStateModel,
        r_inner: f64,
        r_outer: f64,
        dt: f64,
    ) {
        if dt.abs() > 1e-12 {
            if let Some((vx_idx, vy_idx)) = self.get_translation_velocity_indices() {
                if model.p[(vx_idx, vx_idx)] == 0.0 && model.p[(vy_idx, vy_idx)] == 0.0 {
                    let max_shift = (r_outer - r_inner).max(r_inner);
                    let sigma_v0 = max_shift / (3.0 * dt.abs());
                    let var_v0 = sigma_v0 * sigma_v0;
                    model.p[(vx_idx, vx_idx)] = var_v0;
                    model.p[(vy_idx, vy_idx)] = var_v0;
                }
            }
        }
    }

    #[inline]
    fn clear_prior_diagonals(&self, model: &mut LightweightStateModel) {
        if let Some((vx_idx, vy_idx)) = self.get_translation_velocity_indices() {
            model.p[(vx_idx, vx_idx)] = 0.0;
            model.p[(vy_idx, vy_idx)] = 0.0;
        }
    }
}

pub trait NonLinearPhysicsModel: SystemModel {
    /// Evaluates the non-linear observation model h(x) and populates the Jacobian H.
    /// Must write residuals into `ws.scratch_y` and Jacobian rows into `ws.scratch_h`.
    fn evaluate_observation_physics(
        &self,
        model: &LightweightStateModel,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        dt: f64,
    ) -> Result<(), FilterError>;
}

impl NonLinearPhysicsModel for SurfaceModelSchema {
    #[inline]
    fn evaluate_observation_physics(
        &self,
        model: &LightweightStateModel,
        obs_window: &DualApertureWindow,
        aperture: ApertureMode,
        ws: &mut FilterWorkspace,
        dt: f64,
    ) -> Result<(), FilterError> {
        // NOTE: `predict` already projects, and so these equations differ from textbook definitions
        let n_spatial = self.calculate_spatial_terms_count();
        let (vx_idx, vy_idx) = self.get_translation_velocity_indices()
            .ok_or(FilterError::DimensionMismatch)?; 

        let vx = model.x[vx_idx];
        let vy = model.x[vy_idx];
        let total_elements = aperture.element_count(obs_window);

        ws.obs.h.fill(0.0);

        for i in 0..total_elements {
            let xi_shifted = obs_window.coord_x[i] - vx * dt;
            let yi_shifted = obs_window.coord_y[i] - vy * dt;

            let g_xi = self.evaluate_analytical_gradient_x(&model.x, xi_shifted, yi_shifted);
            let g_yi = self.evaluate_analytical_gradient_y(&model.x, xi_shifted, yi_shifted);

            // `predict(dt)` already integrated `kinematic_order > 0` rates into `model.x[0..n_spatial]`
            let mut h_predicted = 0.0;
            for j in 0..n_spatial {
                let coeff = self.calculate_basis_coefficient(j, xi_shifted, yi_shifted);
                h_predicted += model.x[j] * coeff;
                ws.obs.h[(i, j)] = coeff;
            }

            ws.obs.y[i] = obs_window.measurements[i] - h_predicted;

            ws.obs.h[(i, vx_idx)] = -dt * g_xi;
            ws.obs.h[(i, vy_idx)] = -dt * g_yi;
        }
        Ok(())
    }
}
