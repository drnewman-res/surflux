use crate::kernels::{GeomorphicStateView, ReferenceFrame};

/// ## Zeroth-Order Scalar Coefficient (`z_0`)
/// Evaluates the local Taylor polynomial constant term for `k_order` in `frame`.
#[inline(always)]
pub fn calculate_constant(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    view.extract_surface_derivative(0, 0, k_order, frame, integrate_dt)
}

// ORDER 1: FIRST PARTIAL DERIVATIVES (GRADIENT VECTOR)

/// ## Euclidean Gradient Norm (`G = sqrt(p^2 + q^2)`)
#[inline(always)]
pub fn calculate_gradient_norm(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    ((p * p) + (q * q)).sqrt()
}

/// ## Gradient Inclination Angle (`atan(G)` in degrees in [0, 90])
#[inline(always)]
pub fn calculate_gradient_angle_deg(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_gradient_norm(view, k_order, frame, integrate_dt).atan().to_degrees()
}

/// ## Gradient Azimuth ([0, 360] clockwise degrees from +Y / North)
#[inline(always)]
pub fn calculate_gradient_azimuth_deg(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);

    if p.abs() < 1e-12 && q.abs() < 1e-12 {
        return 0.0;
    }

    (450.0 - q.atan2(p).to_degrees()).rem_euclid(360.0)
}

/// ## Azimuth Sine Component (`sin(azimuth)`, West = -1.0 to East = +1.0)
#[inline(always)]
pub fn calculate_azimuth_sine(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_gradient_azimuth_deg(view, k_order, frame, integrate_dt).to_radians().sin()
}

/// ## Azimuth Cosine Component (`cos(azimuth)`, South = -1.0 to North = +1.0)
#[inline(always)]
pub fn calculate_azimuth_cosine(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_gradient_azimuth_deg(view, k_order, frame, integrate_dt).to_radians().cos()
}

// ORDER 2: DIRECTIONAL & NORMAL CURVATURES

/// ## Planar Contour Curvature (`(r*q^2 - 2*p*q*s + t*p^2) / (p^2 + q^2)^(3/2)`)
/// Curvature of level-set contours in the `(x, y)` plane.
/// SIGN CONVENTION: Negate in registry (`-1.0 * ...`) for traditional ridge-positive sign.
#[inline(always)]
pub fn calculate_contour_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        let numerator = (r * q * q) - (2.0 * p * q * s) + (t * p * p);
        let denominator = grad_sq * grad_sq.sqrt();
        numerator / denominator
    } else {
        0.0
    }
}

/// ## Normal Tangential Curvature (`(r*q^2 - 2*p*q*s + t*p^2) / ((p^2 + q^2) * sqrt(1 + p^2 + q^2))`)
/// Normal curvature of the 3D surface perpendicular to the gradient direction.
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_tangential_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        let numerator = (r * q * q) - (2.0 * p * q * s) + (t * p * p);
        let denominator = grad_sq * (1.0 + grad_sq).sqrt();
        numerator / denominator
    } else {
        0.0
    }
}

/// ## Normal Profile Curvature (`(r*p^2 + 2*p*q*s + t*q^2) / ((p^2 + q^2) * (1 + p^2 + q^2)^(3/2))`)
/// Normal curvature of the 3D surface along the gradient direction.
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_profile_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        let numerator = (r * p * p) + (2.0 * p * q * s) + (t * q * q);
        let metric = 1.0 + grad_sq;
        let denominator = grad_sq * metric * metric.sqrt();
        numerator / denominator
    } else {
        0.0
    }
}

/// ## Gradient-Aligned Second Directional Derivative (`(r*p^2 + 2*s*p*q + t*q^2) / (p^2 + q^2)`)
/// 2D Hessian quadratic form projected along the unit gradient vector (without 3D foreshortening).
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_gradient_directional_second_derivative(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        ((r * p * p) + (2.0 * s * p * q) + (t * q * q)) / grad_sq
    } else {
        0.0
    }
}

/// ## Contour-Aligned Second Directional Derivative (`(r*q^2 - 2*s*p*q + t*p^2) / (p^2 + q^2)`)
/// 2D Hessian quadratic form projected along the unit contour tangent `(-q, p) / G`.
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_contour_directional_second_derivative(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        ((r * q * q) - (2.0 * s * p * q) + (t * p * p)) / grad_sq
    } else {
        0.0
    }
}

// ORDER 2: INTRINSIC & EXTRINSIC PRINCIPAL INVARIANTS

/// ## Gaussian Curvature (`K = (r*t - s^2) / (1 + p^2 + q^2)^2`)
/// Intrinsic product of principal curvatures (`K_min * K_max`). Sign-invariant under surface orientation.
#[inline(always)]
pub fn calculate_gaussian_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let metric = 1.0 + (p * p) + (q * q);
    ((r * t) - (s * s)) / (metric * metric)
}

/// ## Mean Curvature (`H = ((1 + q^2)*r - 2*p*q*s + (1 + p^2)*t) / (2 * (1 + p^2 + q^2)^(3/2))`)
/// Extrinsic arithmetic mean of principal curvatures (`0.5 * (K_min + K_max)`).
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_mean_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let p2 = p * p;
    let q2 = q * q;
    let metric = 1.0 + p2 + q2;

    let numerator = ((1.0 + q2) * r) - (2.0 * p * q * s) + ((1.0 + p2) * t);
    let denominator = 2.0 * metric * metric.sqrt();

    numerator / denominator
}

/// ## Deviatoric Curvature / Unsphericity (`M = sqrt(H^2 - K) = 0.5 * (K_max - K_min)`)
/// Non-negative measure of local departure from a spherical cap.
#[inline(always)]
pub fn calculate_deviatoric_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let h = calculate_mean_curvature(view, k_order, frame, integrate_dt);
    let k = calculate_gaussian_curvature(view, k_order, frame, integrate_dt);

    let discriminant = (h * h) - k;
    if discriminant > 0.0 {
        discriminant.sqrt()
    } else {
        0.0
    }
}

/// ## Minimal Principal Curvature (`K_min = H - sqrt(H^2 - K)`)
/// Minimum eigenvalue of the 3D shape operator (Weingarten map).
/// SIGN CONVENTION: Negated and swap min/max in registry if convexity-positive ordering is desired.
#[inline(always)]
pub fn calculate_principal_curvature_min(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_mean_curvature(view, k_order, frame, integrate_dt)
        - calculate_deviatoric_curvature(view, k_order, frame, integrate_dt)
}

/// ## Maximal Principal Curvature (`K_max = H + sqrt(H^2 - K)`)
/// Maximum eigenvalue of the 3D shape operator (Weingarten map).
/// SIGN CONVENTION: Negated and swap min/max in registry if convexity-positive ordering is desired.
#[inline(always)]
pub fn calculate_principal_curvature_max(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_mean_curvature(view, k_order, frame, integrate_dt)
        + calculate_deviatoric_curvature(view, k_order, frame, integrate_dt)
}

/// ## Casorati Curvature (`C = sqrt((K_max^2 + K_min^2) / 2) = sqrt(2*H^2 - K)`)
/// Rotation-invariant root-mean-square magnitude of principal surface bending.
#[inline(always)]
pub fn calculate_casorati_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let k_min = calculate_principal_curvature_min(view, k_order, frame, integrate_dt);
    let k_max = calculate_principal_curvature_max(view, k_order, frame, integrate_dt);
    (((k_max * k_max) + (k_min * k_min)) / 2.0).sqrt()
}

/// ## Koenderink Shape Index (`I_S = (2 / pi) * atan2(K_max + K_min, K_max - K_min)`)
/// Dimensionless scale-invariant landform classifier in [-1.0, 1.0].
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) if mapping cup = -1 and cap = +1.
#[inline(always)]
pub fn calculate_shape_index(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let k_min = calculate_principal_curvature_min(view, k_order, frame, integrate_dt);
    let k_max = calculate_principal_curvature_max(view, k_order, frame, integrate_dt);

    let spread = k_max - k_min;
    if spread.abs() > 1e-12 {
        (2.0 / std::f64::consts::PI) * (k_max + k_min).atan2(spread)
    } else {
        0.0
    }
}

/// ## Total Curvature Invariant (`sqrt(4*H^2 - 2*K) = sqrt(K_max^2 + K_min^2)`)
/// Frobenius norm of the 3D Weingarten shape operator (`sqrt(2) * Casorati`).
#[inline(always)]
pub fn calculate_weingarten_frobenius_norm(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let h = calculate_mean_curvature(view, k_order, frame, integrate_dt);
    let k = calculate_gaussian_curvature(view, k_order, frame, integrate_dt);

    let expr = (4.0 * h * h) - (2.0 * k);
    if expr > 0.0 {
        expr.sqrt()
    } else {
        0.0
    }
}

// ORDER 2: DERIVED CURVATURE COMBINATIONS

/// ## Normal Curvature Anisotropy / Difference Curvature (`E = 0.5 * (K_profile - K_tangential)`)
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) if using negated profile/tangential signs.
#[inline(always)]
pub fn calculate_normal_curvature_anisotropy(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    0.5 * (calculate_profile_curvature(view, k_order, frame, integrate_dt)
        - calculate_tangential_curvature(view, k_order, frame, integrate_dt))
}

/// ## Normal Curvature Product / Accumulation Curvature (`K_a = K_tangential * K_profile`)
/// Product of orthogonal normal curvatures along gradient and contour directions (sign-invariant).
#[inline(always)]
pub fn calculate_normal_curvature_product(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_tangential_curvature(view, k_order, frame, integrate_dt)
        * calculate_profile_curvature(view, k_order, frame, integrate_dt)
}

/// ## Horizontal Excess Curvature (`M - E`)
/// SIGN CONVENTION: Recompute or adjust sign in registry if using negated E.
#[inline(always)]
pub fn calculate_horizontal_excess_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_deviatoric_curvature(view, k_order, frame, integrate_dt)
        - calculate_normal_curvature_anisotropy(view, k_order, frame, integrate_dt)
}

/// ## Vertical Excess Curvature (`M + E`)
/// SIGN CONVENTION: Recompute or adjust sign in registry if using negated E.
#[inline(always)]
pub fn calculate_vertical_excess_curvature(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    calculate_deviatoric_curvature(view, k_order, frame, integrate_dt)
        + calculate_normal_curvature_anisotropy(view, k_order, frame, integrate_dt)
}

// ORDER 2: PLANAR 2D HESSIAN INVARIANTS

/// ## Planar Laplacian (`Lz = trace(H_2D) = r + t`)
#[inline(always)]
pub fn calculate_laplacian(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);
    r + t
}

/// ## Planar Hessian Minimum Eigenvalue (`lambda_min(H_2D) = 0.5*(r + t) - sqrt((0.5*(r - t))^2 + s^2)`)
/// Minimum eigenvalue of the 2D Hessian matrix `[r, s; s, t]`.
/// SIGN CONVENTION: Negate in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_hessian_eigenvalue_min(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let mean_term = 0.5 * (r + t);
    let diff_term = 0.5 * (r - t);
    let radius = ((diff_term * diff_term) + (s * s)).sqrt();

    mean_term - radius
}

/// ## Planar Hessian Maximum Eigenvalue (`lambda_max(H_2D) = 0.5*(r + t) + sqrt((0.5*(r - t))^2 + s^2)`)
/// Maximum eigenvalue of the 2D Hessian matrix `[r, s; s, t]`.
/// SIGN CONVENTION: Negated in registry (`-1.0 * ...`) for traditional convexity-positive sign.
#[inline(always)]
pub fn calculate_hessian_eigenvalue_max(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let mean_term = 0.5 * (r + t);
    let diff_term = 0.5 * (r - t);
    let radius = ((diff_term * diff_term) + (s * s)).sqrt();

    mean_term + radius
}

/// ## Planar Hessian Component Sum (`r + s + t`)
#[inline(always)]
pub fn calculate_hessian_component_sum(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);
    r + s + t
}

/// ## Planar Hessian Unique Entry Square Sum (`r^2 + s^2 + t^2`)
#[inline(always)]
pub fn calculate_hessian_unique_square_sum(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);
    (r * r) + (s * s) + (t * t)
}

// ORDER 2 & 3: FLOWLINE TORSION & CURVATURE DEFLECTIONS

/// ## Geodesic Torsion / Streamline Rotor (`((p^2 - q^2)*s - p*q*(r - t)) / (p^2 + q^2)^(3/2)`)
/// Measures twist of the normal frame along gradient flowlines.
#[inline(always)]
pub fn calculate_streamline_torsion(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        let numerator = ((p * p - q * q) * s) - (p * q * (r - t));
        let denominator = grad_sq * grad_sq.sqrt();
        numerator / denominator
    } else {
        0.0
    }
}

/// ## Squared Torsion Invariant / Ring Curvature (`(((p^2 - q^2)*s - p*q*(r - t)) / ((p^2 + q^2)*(1 + p^2 + q^2)))^2`)
#[inline(always)]
pub fn calculate_squared_torsion_invariant(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let s = view.extract_surface_derivative(1, 1, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);
    if grad_sq > 1e-12 {
        let numerator = ((p * p - q * q) * s) - (p * q * (r - t));
        let denominator = grad_sq * (1.0 + grad_sq);
        let ratio = numerator / denominator;
        ratio * ratio
    } else {
        0.0
    }
}

/// ## Third-Order Horizontal Curvature Deflection (`Dkh`)
/// SIGN CONVENTION: Adjust sign in registry if using negated tangential curvature.
#[inline(always)]
pub fn calculate_horizontal_curvature_deflection(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);

    let g = view.extract_surface_derivative(3, 0, k_order, frame, integrate_dt);
    let h = view.extract_surface_derivative(0, 3, k_order, frame, integrate_dt);
    let k = view.extract_surface_derivative(2, 1, k_order, frame, integrate_dt);
    let m = view.extract_surface_derivative(1, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);

    if grad_sq > 1e-12 {
        let mut dkh = (g * q * q * q) - (h * p * p * p) + (3.0 * p * q * ((p * m) - (q * k)));
        
        dkh /= (grad_sq * grad_sq * grad_sq + (1.0 + grad_sq)).sqrt();

        let torsion = calculate_streamline_torsion(view, k_order, frame, integrate_dt);
        let tan_curv = calculate_tangential_curvature(view, k_order, frame, integrate_dt);
        let compensation = torsion * tan_curv * ((2.0 + 3.0 * grad_sq) / (1.0 + grad_sq));
        
        dkh - compensation
    } else {
        0.0
    }
}
/// ## Third-Order Vertical Curvature Deflection (Dkv)
/// SIGN CONVENTION: Adjust sign in registry if using negated profile curvature.
#[inline(always)]
pub fn calculate_vertical_curvature_deflection(view: &GeomorphicStateView, k_order: usize, frame: ReferenceFrame, integrate_dt: bool) -> f64 {
    let p = view.extract_surface_derivative(1, 0, k_order, frame, integrate_dt);
    let q = view.extract_surface_derivative(0, 1, k_order, frame, integrate_dt);
    let r = view.extract_surface_derivative(2, 0, k_order, frame, integrate_dt);
    let t = view.extract_surface_derivative(0, 2, k_order, frame, integrate_dt);
    let g = view.extract_surface_derivative(3, 0, k_order, frame, integrate_dt);
    let h = view.extract_surface_derivative(0, 3, k_order, frame, integrate_dt);
    let k = view.extract_surface_derivative(2, 1, k_order, frame, integrate_dt);
    let m = view.extract_surface_derivative(1, 2, k_order, frame, integrate_dt);

    let grad_sq = (p * p) + (q * q);

    if grad_sq > 1e-12 {
        let metric = 1.0 + grad_sq;
        let mut dkv = (m * q * q * q) - (k * p * p * p) + (2.0 * p * q * ((q * k) - (p * m))) - (p * q * ((q * h) - (p * g)));
        
        dkv /= (grad_sq.powi(3) + metric.powi(3)).sqrt();
        
        let le = (2.0 * (r + t)) / metric.powi(3).sqrt();
        let prof_curv = calculate_profile_curvature(view, k_order, frame, integrate_dt);
        let ri = prof_curv * ((2.0 + 5.0 * grad_sq) / metric);
        let torsion = calculate_streamline_torsion(view, k_order, frame, integrate_dt);

        dkv - (torsion * (le + ri))
    } else {
        0.0
    }
}
