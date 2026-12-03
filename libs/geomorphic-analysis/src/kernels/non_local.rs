use crate::kernels::{GeomorphicStateView, ParameterRequest};

// 3D TRANSLATION VELOCITY & DISPLACEMENT VECTORS

/// ## Horizontal X Velocity (`v_x` in `L / T`)
#[inline(always)]
pub fn calculate_vx(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    view.extract_parameter(ParameterRequest::TranslationX { apply_weighting })
}

/// ## Horizontal Y Velocity (`v_y` in `L / T`)
#[inline(always)]
pub fn calculate_vy(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    view.extract_parameter(ParameterRequest::TranslationY { apply_weighting })
}

/// ## Vertical Z Velocity (`v_z` in `L / T`, honors `view.frame`)
#[inline(always)]
pub fn calculate_vz(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    view.extract_parameter(ParameterRequest::Kinematic {
        x_order: 0,
        y_order: 0,
        k_order: 1,
        frame: view.frame,
        apply_weighting,
    })
}

/// ## 2D Planar Horizontal Speed (`||v_xy|| = sqrt(vx^2 + vy^2)`)
#[inline(always)]
pub fn calculate_planar_velocity(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    let vx = calculate_vx(view, apply_weighting);
    let vy = calculate_vy(view, apply_weighting);
    ((vx * vx) + (vy * vy)).sqrt()
}

/// ## 3D Spatial Speed (`||v_xyz|| = sqrt(vx^2 + vy^2 + vz^2)`)
#[inline(always)]
pub fn calculate_spatial_velocity(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    let vx = calculate_vx(view, apply_weighting);
    let vy = calculate_vy(view, apply_weighting);
    let vz = calculate_vz(view, apply_weighting);
    ((vx * vx) + (vy * vy) + (vz * vz)).sqrt()
}

/// ## Horizontal Motion Azimuth ([0, 360] degrees clockwise from North)
#[inline(always)]
pub fn calculate_motion_azimuth(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    let vx = calculate_vx(view, apply_weighting);
    let vy = calculate_vy(view, apply_weighting);

    if vx.abs() < 1e-12 && vy.abs() < 1e-12 {
        return 0.0;
    }
    (450.0 - vy.atan2(vx).to_degrees()).rem_euclid(360.0)
}

/// ## 3D Trajectory Inclination Pitch (`atan2(vz, ||v_xy||)` in degrees)
#[inline(always)]
pub fn calculate_motion_inclination(view: &GeomorphicStateView, apply_weighting: bool) -> f64 {
    let v_xy = calculate_planar_velocity(view, apply_weighting);
    let vz = calculate_vz(view, apply_weighting);

    if v_xy < 1e-12 && vz.abs() < 1e-12 {
        return 0.0;
    }
    vz.atan2(v_xy).to_degrees()
}
