use crate::kernels::{GeomorphicStateView, ParameterRequest, ReferenceFrame};

/// ## Volumetric Displacement Budget (`V` in `L^3`)
/// Integrates the quadratic change rate surface over a cell footprint `[-omega_x, omega_x] x [-omega_y, omega_y]`
/// across elapsed interval `dt`.
#[inline]
pub fn calculate_volumetric_displacement(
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

    let mut total_volume = 0.0;

    for k in 1..=kin_order {
        let mut m = 0;
        let mut fact_2m_plus_1 = 1.0; // (2m + 1)!
        let mut pow_wx = omega_x;      // omega_x^(2m + 1)
        let wx_sq = omega_x * omega_x;

        while 2 * m <= poly_order {
            let mut n = 0;
            let mut fact_2n_plus_1 = 1.0; // (2n + 1)!
            let mut pow_wy = omega_y;      // omega_y^(2n + 1)
            let wy_sq = omega_y * omega_y;

            while 2 * m + 2 * n <= poly_order {
                let deriv = view.extract_surface_derivative(2 * m, 2 * n, k, frame, true);
                let weight = (4.0 * pow_wx * pow_wy) / (fact_2m_plus_1 * fact_2n_plus_1);
                total_volume += weight * deriv;

                n += 1;
                fact_2n_plus_1 *= ((2 * n) * (2 * n + 1)) as f64;
                pow_wy *= wy_sq;
            }

            m += 1;
            fact_2m_plus_1 *= ((2 * m) * (2 * m + 1)) as f64;
            pow_wx *= wx_sq;
        }
    }

    total_volume
}

/// ## Geodetic Aspect Drift Rate (`dpsi/dt` in `rad / T``)
/// Evaluates the instantaneous angular rotation rate of the steepest slope azimuth vector.
#[inline(always)]
pub fn calculate_aspect_drift_rate(view: &GeomorphicStateView, frame: ReferenceFrame) -> f64 {
    let w = view.prob_weighted;
    let p = view.extract_parameter(ParameterRequest::Derivative { x_order: 1, y_order: 0, frame });
    let q = view.extract_parameter(ParameterRequest::Derivative { x_order: 0, y_order: 1, frame });
    let p_dot = view.extract_parameter(ParameterRequest::Kinematic { x_order: 1, y_order: 0, k_order: 1, frame, apply_weighting: w });
    let q_dot = view.extract_parameter(ParameterRequest::Kinematic { x_order: 0, y_order: 1, k_order: 1, frame, apply_weighting: w });

    let grad_sq = (p * p) + (q * q);
    if grad_sq <= 1e-12 {
        0.0
    } else {
        ((p * q_dot) - (q * p_dot)) / grad_sq
    }
}

/// ## Geodetic Aspect Acceleration Rate (`d^2psi/dt^2` in `rad / T^2`)
/// Evaluates the second-order angular acceleration of the steepest slope azimuth vector.
#[inline(always)]
pub fn calculate_aspect_acceleration_rate(view: &GeomorphicStateView, frame: ReferenceFrame) -> f64 {
    let p = view.extract_parameter(ParameterRequest::Derivative { x_order: 1, y_order: 0, frame });
    let q = view.extract_parameter(ParameterRequest::Derivative { x_order: 0, y_order: 1, frame });
    let p_dot = view.extract_parameter(ParameterRequest::Kinematic { x_order: 1, y_order: 0, k_order: 1, frame, apply_weighting: false });
    let q_dot = view.extract_parameter(ParameterRequest::Kinematic { x_order: 0, y_order: 1, k_order: 1, frame, apply_weighting: false });

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        let p_ddot = view.extract_parameter(ParameterRequest::Kinematic { x_order: 1, y_order: 0, k_order: 2, frame, apply_weighting: false });
        let q_ddot = view.extract_parameter(ParameterRequest::Kinematic { x_order: 0, y_order: 2, k_order: 2, frame, apply_weighting: false });

        let d_num = (p * q_ddot) - (q * p_ddot);
        let num = (p * q_dot) - (q * p_dot);
        let d_den = 2.0 * ((p * p_dot) + (q * q_dot));

        let term1 = d_num / grad_sq;
        let term2 = (num * d_den) / (grad_sq * grad_sq);
        term1 - term2
    } else {
        0.0
    }
}
