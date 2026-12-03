use lightweight_statemodel::telemetry::TelemetryRecord;

// DIAGNOSTIC SIDECAR TELEMETRY KERNEL

/// ## Parse Normalized Innovation Squared (NIS)
/// 
/// Pulls the a priori normalized error tracker directly from the sidecar record.
/// High localized NIS values identify exactly where unexpected geomorphic changes 
/// occurred between survey epochs.
#[inline(always)]
pub fn parse_nis(record: &TelemetryRecord) -> f64 {
    record.nis as f64
}

/// ## Parse Root Mean Squared Error (RMSE)
/// 
/// Pulls the localized a posteriori model fit metric. Quantifies how well the 
/// polynomial patch generalizes local surface complexity under active sensor noise.
#[inline(always)]
pub fn parse_rmse(record: &TelemetryRecord) -> f64 {
    record.rmse as f64
}

/// ## Parse Kullback-Leibler Information Gain (D_KL)
/// 
/// Pulls the a posteriori informational entropy harvest directly from the sidecar record.
/// High localized D_KL values identify exactly where the latest survey pass brought new 
/// clarity to the kinematic parameter estimations, filtering out redundant points.
#[inline(always)]
pub fn parse_d_kl(record: &TelemetryRecord) -> f64 {
    record.d_kl as f64
}

/// ## Parse Adaptive Fading Factor (Alpha)
/// 
/// Pulls the NEES-derived covariance scaling factor (`alpha` in [0.0, 1.0]) from the sidecar record.
/// A value of `1.0` indicates nominal linear tracking, values between >0.0 indicate active 
/// prior covariance inflation to absorb moderate terrain shifts, and 0.0 indicates a hard filter reset.
#[inline(always)]
pub fn parse_alpha(record: &TelemetryRecord) -> f64 {
    record.alpha as f64
}

/// ## Parse Catastrophic Reset Indicator (`alpha == 0`)
/// 
/// Evaluates whether the cell experienced a complete breakdown in temporal continuity that triggered
/// an information-theoretic state reset (`1.0` = reset occurred, `0.0` = continuous tracking).
/// Identifies landslide scarps, bank collapses, or rank-deficient fallbacks where prior history was wiped.
#[inline(always)]
pub fn parse_catastrophic_reset(record: &TelemetryRecord) -> f64 {
    if record.alpha <= 1e-6 {
        1.0
    } else {
        0.0
    }
}

/// ## Parse State Discrepancy Index (Chi-Squared Jump)
/// 
/// Pulls the continuous Mahalanobis distance (`delta_x^T * P_prior^-1 * delta_x`) between the predicted
/// Eulerian prior surface and the incoming WLS surface regression. Quantifies the physical severity of 
/// structural geomorphic breaks even after `alpha` saturates at `0.0`.
#[inline(always)]
pub fn parse_state_discrepancy(record: &TelemetryRecord) -> f64 {
    record.state_discrepancy as f64
}

/// ## Parse Valid Core Observation Count
/// 
/// Pulls the exact count of unmasked observations inside the inner estimation footprint (`valid_count_core`)
/// that contributed to the cell update. Highlights localized point-cloud density gradients or `NoData` edge effects.
#[inline(always)]
pub fn parse_valid_obs_count(record: &TelemetryRecord) -> f64 {
    record.valid_obs_count as f64
}

/// ## Parse IEKF Gauss-Newton Iteration Count
/// 
/// Pulls the number of iterative re-linearization loops executed during non-linear horizontal advection
/// tracking (`0` for standard linear passes). Elevated counts pinpoint complex, high-curvature terrain
/// fronts requiring extra optimization steps to converge.
#[inline(always)]
pub fn parse_iekf_iterations(record: &TelemetryRecord) -> f64 {
    record.iekf_iterations as f64
}
