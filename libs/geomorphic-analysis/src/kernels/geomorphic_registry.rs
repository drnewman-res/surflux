use strum::{EnumIter, Display, EnumString, EnumMessage};
use crate::kernels::{LayerExecutionTrack, geometry, morphodynamics, non_local, telemetry, uncertainty};

use lightweight_statemodel::KinematicSurfaceSchema;
use crate::kernels::ReferenceFrame;

/// Declares which reference frames, probability weightings, and minimum state schemas
/// are physically valid for a given `GeomorphicParameter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterCapabilities {
    /// Whether `ReferenceFrame::Eulerian` vs. `ReferenceFrame::Lagrangian` changes the output.
    /// `false` for telemetry, covariance entropies, and frame-invariant metrics.
    pub supports_frame: bool,

    /// Whether Chi-squared significance weighting (`prob_weighted = true`) is physically valid.
    /// `true` only for kinematic rates and translation velocities (`k_order >= 1`).
    pub supports_prob_weighting: bool,

    /// Minimum polynomial spatial order required (`0` = constant, `1` = slope, `2` = curvature, `3` = deflection).
    pub min_polynomial_order: usize,

    /// Minimum kinematic temporal order required (`0` = static, `1` = velocity/rate, `2` = acceleration).
    pub min_kinematic_order: usize,

    /// Whether horizontal advection tracking (`schema.translation == true`) is required.
    pub requires_translation: bool,
}

impl ParameterCapabilities {
    /// Evaluates whether this parameter can produce non-trivial output under the loaded lsma schema.
    #[inline]
    pub fn is_compatible_with_schema(&self, schema: &KinematicSurfaceSchema) -> bool {
        schema.polynomial_order >= self.min_polynomial_order
            && schema.kinematic_order >= self.min_kinematic_order
            && (!self.requires_translation || schema.translation)
    }

    /// Evaluates whether switching Eulerian vs. Lagrangian produces distinct values under schema.
    #[inline]
    pub fn has_distinct_frames(&self, schema: &KinematicSurfaceSchema) -> bool {
        self.supports_frame && schema.translation
    }
}

/// ## Pipeline Export Specification
/// Pairs a `GeomorphicParameter` with its requested evaluation modifiers
/// to produce a single output GeoTIFF raster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExportRasterRequest {
    pub parameter: GeomorphicParameter,
    pub frame: ReferenceFrame,
    pub prob_weighted: bool,
}

impl ExportRasterRequest {
    /// Constructs a sanitized request, automatically clamping unsupported modifiers
    /// to their canonical defaults (`ReferenceFrame::Eulerian`, `prob_weighted = false`).
    #[inline]
    pub fn new(parameter: GeomorphicParameter, frame: ReferenceFrame, prob_weighted: bool) -> Self {
        let caps = parameter.capabilities();
        Self {
            parameter,
            frame: if caps.supports_frame { frame } else { ReferenceFrame::Eulerian },
            prob_weighted: if caps.supports_prob_weighting { prob_weighted } else { false },
        }
    }

    /// Generates an unambiguous output filename stem (e.g., `"slopedeg_eulerian"` or `"velocityx_lagrangian_weighted"`).
    pub fn to_file_name_stem(&self) -> String {
        let caps = self.parameter.capabilities();
        let base = format!("{:?}", self.parameter).to_lowercase();

        let frame_suffix = if caps.supports_frame {
            match self.frame {
                ReferenceFrame::Eulerian => "_eulerian",
                ReferenceFrame::Lagrangian => "_lagrangian",
            }
        } else {
            ""
        };

        let weight_suffix = if caps.supports_prob_weighting && self.prob_weighted {
            "_weighted"
        } else {
            ""
        };

        format!("{}{}{}", base, frame_suffix, weight_suffix)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumIter, Display)]
pub enum ParameterCategory { // for the GUI/CLI
    #[strum(serialize = "Surface Geometry")]
    SurfaceGeometry,
    #[strum(serialize = "Elevation & Shape Rates")]
    KinematicRates,
    #[strum(serialize = "Net Displacement & Volume")]
    IntegratedDisplacement,
    #[strum(serialize = "3D Translation & Trajectory")]
    Advection,
    #[strum(serialize = "Uncertainty & Information")]
    Uncertainty,
    #[strum(serialize = "Filter Diagnostics & Telemetry")]
    Telemetry,
}

/// # Master Programmatic Geomorphic Parameter Catalog
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumIter, Display, EnumString, EnumMessage)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum GeomorphicParameter {
    #[strum(message = "Trend-smoothed local topographic elevation extracted from the state vector.")]
    Elevation,
    #[strum(message = "Absolute magnitude of the local horizontal surface gradient vector.")]
    Gradient,
    #[strum(message = "Local surface pitch field expressed in angular decimal degrees (0° to 90°).")]
    SlopeDeg,
    #[strum(message = "Topographic flow direction in compass degrees clockwise from North (0° to 360°).")]
    Aspect,
    #[strum(message = "Directional sine component of the surface aspect tracking from West (-1.0) to East (+1.0).")]
    Eastness,
    #[strum(message = "Directional cosine component of the surface aspect tracking from South (-1.0) to North (+1.0).")]
    Northness,
    #[strum(message = "Horizontal land-surface contour line convergence or divergence curvature.")]
    PlanCurvature,
    #[strum(message = "Land-surface normal curvature evaluated perpendicular to the line of steepest descent.")]
    TangentialCurvature,
    #[strum(message = "Land-surface normal curvature evaluated directly along the line of steepest descent.")]
    ProfileCurvature,
    #[strum(message = "Intrinsic geometric bending invariant (product of principal curvatures) identifying saddles, domes, and troughs.")]
    GaussianCurvature,
    #[strum(message = "Extrinsic arithmetic average of principal surface curvatures across the local landscape cell.")]
    MeanCurvature,
    #[strum(message = "Half the difference between profile and tangential normal curvatures measuring local bending anisotropy.")]
    DifferenceCurvature,
    #[strum(message = "Deviatoric curvature measuring non-spherical spatial surface distortion or flattening.")]
    UnsphereCurvature,
    #[strum(message = "Product of tangential and profile normal curvatures tracking flow convergence and acceleration.")]
    AccumulationCurvature,
    #[strum(message = "Squared geodesic streamline torsion invariant tracking normal-frame twisting along flowlines.")]
    RingCurvature,
    #[strum(message = "Geodesic torsion (rotor) measuring lateral twisting of contour and slope lines.")]
    Rotor,
    #[strum(message = "Planar Laplacian (trace of the 2D Hessian) measuring pure isotropic second-derivative surface diffusion.")]
    Laplacian,
    #[strum(message = "Morphological structural offset computed as unsphere curvature minus difference curvature.")]
    HorizontalExcessCurvature,
    #[strum(message = "Morphological structural offset computed as unsphere curvature plus difference curvature.")]
    VerticalExcessCurvature,
    #[strum(message = "Continuous dimensionless Koenderink metric (-1.0 to +1.0) classifying scale-independent landforms.")]
    ShapeIndex,
    #[strum(message = "Frobenius norm of the 3D Weingarten shape operator combining mean and Gaussian curvatures.")]
    TotalCurvatureInvariant,
    #[strum(message = "Casorati root-mean-square magnitude of principal surface bending intensity.")]
    Curvedness,
    #[strum(message = "Non-invariant linear summation of unique second-order partial spatial derivatives (r + s + t).")]
    TotalCurvature,
    #[strum(message = "Squared summation of unique second-order partial spatial derivatives (r^2 + s^2 + t^2).")]
    TotalSquaredCurvature,
    #[strum(message = "Minimal principal eigenvalue of the planar 2D surface Hessian matrix.")]
    MinDerivativeCurvature,
    #[strum(message = "Maximal principal eigenvalue of the planar 2D surface Hessian matrix.")]
    MaxDerivativeCurvature,
    #[strum(message = "Second directional derivative evaluated directly along the horizontal slope azimuth vector.")]
    SlopeSecondDerivative,
    #[strum(message = "Second directional derivative evaluated perpendicular to the horizontal slope azimuth vector.")]
    ContourSecondDerivative,
    #[strum(message = "Third-order horizontal deflection rate of contour lines across active bending fields.")]
    HorizontalCurvatureDeflection,
    #[strum(message = "Third-order vertical deflection rate of slope profiles across active bending fields.")]
    VerticalCurvatureDeflection,

    #[strum(message = "Magnitude of the instantaneous spatial gradient of vertical elevation change rate.")]
    SpatioTemporalGradient,
    #[strum(message = "Compass orientation (0° to 360° clockwise from North) of the instantaneous elevation rate gradient.")]
    SpatioTemporalOrientation,
    #[strum(message = "Second directional derivative of the elevation rate surface along its instantaneous gradient vector.")]
    SpatioTemporalProfileCurling,
    #[strum(message = "Minimal principal eigenvalue of the planar 2D Hessian of the elevation change rate surface.")]
    SpatioTemporalMinCurvature,
    #[strum(message = "Maximal principal eigenvalue of the planar 2D Hessian of the elevation change rate surface.")]
    SpatioTemporalMaxCurvature,
    #[strum(message = "Planar Laplacian of the elevation change rate surface measuring isotropic rate diffusion.")]
    SpatioTemporalLaplacian,

    #[strum(message = "Net volumetric mass displacement budget integrated across the cell footprint over elapsed time.")]
    VolumetricDisplacement,
    #[strum(message = "Intrinsic Gaussian curvature computed across the time-integrated material displacement surface.")]
    DisplacedGaussianCurvature,
    #[strum(message = "Extrinsic mean curvature computed across the time-integrated material displacement surface.")]
    DisplacedMeanCurvature,
    #[strum(message = "Deviatoric unsphericity index computed across the time-integrated material displacement surface.")]
    DisplacedUnsphericity,
    #[strum(message = "Dimensionless Koenderink shape index computed across the time-integrated material displacement surface.")]
    DisplacedShapeIndex,
    #[strum(message = "Casorati total bending intensity magnitude on the time-integrated material displacement surface.")]
    DisplacedCasorati,
    #[strum(message = "Planar contour curvature mapped across the time-integrated material displacement surface.")]
    DisplacedPlanCurvature,
    #[strum(message = "Normal tangential curvature mapped across the time-integrated material displacement surface.")]
    DisplacedTangentialCurvature,
    #[strum(message = "Normal profile curvature mapped across the time-integrated material displacement surface.")]
    DisplacedProfileCurvature,
    #[strum(message = "Normal curvature anisotropy (difference curvature) across the time-integrated displacement surface.")]
    DisplacedDifferenceCurvature,
    #[strum(message = "Horizontal excess curvature computed across the time-integrated material displacement surface.")]
    DisplacedHorizontalExcessCurvature,
    #[strum(message = "Vertical excess curvature computed across the time-integrated material displacement surface.")]
    DisplacedVerticalExcessCurvature,
    #[strum(message = "Accumulation curvature product computed across the time-integrated material displacement surface.")]
    DisplacedAccumulationCurvature,
    #[strum(message = "Squared streamline torsion (ring curvature) across the time-integrated displacement surface.")]
    DisplacedRingCurvature,
    #[strum(message = "Streamline geodesic torsion (rotor) across the time-integrated material displacement surface.")]
    DisplacedRotor,
    #[strum(message = "Planar Laplacian tracking net spatial diffusion of material deposition or evacuation.")]
    DisplacedLaplacian,
    #[strum(message = "Minimal principal eigenvalue of the planar 2D Hessian for the time-integrated displacement surface.")]
    DisplacedMinDerivativeCurvature,
    #[strum(message = "Maximal principal eigenvalue of the planar 2D Hessian for the time-integrated displacement surface.")]
    DisplacedMaxDerivativeCurvature,
    #[strum(message = "Second directional derivative along the gradient azimuth on the time-integrated displacement surface.")]
    DisplacedSlopeSecondDerivative,
    #[strum(message = "Second directional derivative along the contour tangent on the time-integrated displacement surface.")]
    DisplacedContourSecondDerivative,
    #[strum(message = "Magnitude of the second-order spatial acceleration gradient vector tracking surge intensification.")]
    AccelerationGradient,
    #[strum(message = "Instantaneous angular rotation rate (rad/T) of the horizontal terrain slope azimuth vector.")]
    AspectDriftRate,
    #[strum(message = "Instantaneous angular acceleration rate (rad/T^2) of the horizontal terrain slope azimuth vector.")]
    AspectAccelerationRate,

    #[strum(message = "Joint Chi-squared significance probability that all first-order surface change rate fields are non-zero.")]
    TotalChangeProbability,
    #[strum(message = "Joint Chi-squared significance probability that first-order surface shape change parameters are non-zero.")]
    ShapeChangeProbability,
    #[strum(message = "One-dimensional Chi-squared significance probability that the vertical elevation rate is non-zero.")]
    VerticalDisplacementProbability,

    #[strum(message = "Total joint Shannon differential entropy (nats) across all static surface parameters.")]
    StaticTotalEntropy,
    #[strum(message = "Shannon differential entropy (nats) evaluated strictly across static surface shape parameters.")]
    StaticShapeEntropy,
    #[strum(message = "Shannon differential entropy (nats) of the static surface elevation intercept parameter.")]
    StaticConstantEntropy,
    #[strum(message = "Mutual information cross-talk (nats) between the static elevation intercept and shape parameters.")]
    StaticConstantShapeMutualInformation,
    #[strum(message = "Maximum principal eigenvalue of the static covariance block mapping worst-case parameter error.")]
    StaticMaxSpectralUncertainty,
    #[strum(message = "Normalized off-diagonal Frobenius ratio (0.0 to 1.0) quantifying structural coupling within static parameters.")]
    StaticIntraCouplingNorm,

    #[strum(message = "Total joint Shannon differential entropy (nats) across first-order kinematic rate parameters.")]
    KinematicTotalEntropy,
    #[strum(message = "Shannon differential entropy (nats) evaluated strictly across first-order kinematic shape rate parameters.")]
    KinematicShapeEntropy,
    #[strum(message = "Shannon differential entropy (nats) of the first-order vertical elevation rate parameter.")]
    KinematicConstantEntropy,
    #[strum(message = "Mutual information cross-talk (nats) between the vertical rate intercept and kinematic shape rates.")]
    KinematicConstantShapeMutualInformation,
    #[strum(message = "Maximum principal eigenvalue of the kinematic covariance block mapping worst-case rate error.")]
    KinematicMaxSpectralUncertainty,
    #[strum(message = "Normalized off-diagonal Frobenius ratio (0.0 to 1.0) quantifying structural coupling within kinematic rates.")]
    KinematicIntraCouplingNorm,
    #[strum(message = "One-standard-deviation (1-sigma) vertical elevation displacement uncertainty (L) over elapsed time.")]
    VerticalDisplacementUncertainty,
    #[strum(message = "One-standard-deviation (1-sigma) volumetric mass displacement uncertainty (L^3) propagated across the cell footprint.")]
    VolumetricDisplacementUncertainty,

    #[strum(message = "Joint Shannon differential entropy (nats) of the 2x2 horizontal advection velocity covariance block.")]
    PlanarVelocityEntropy,
    #[strum(message = "Maximum principal eigenvalue of the 2x2 horizontal velocity covariance block mapping worst-case speed error.")]
    MaxSpectralVelocityUncertainty,
    #[strum(message = "Geodetic compass heading (0° to 360° clockwise from North) of the major axis of the velocity error ellipse.")]
    ErrorEllipseAzimuth,

    #[strum(message = "Horizontal advection velocity component along the spatial X-axis.")]
    VelocityX,
    #[strum(message = "Horizontal advection velocity component along the spatial Y-axis.")]
    VelocityY,
    #[strum(message = "Vertical elevation change velocity component along the spatial Z-axis.")]
    VelocityZ,
    #[strum(message = "Horizontal advection displacement distance traversed along the spatial X-axis over elapsed time.")]
    DistanceX,
    #[strum(message = "Horizontal advection displacement distance traversed along the spatial Y-axis over elapsed time.")]
    DistanceY,
    #[strum(message = "Vertical elevation displacement distance traversed along the spatial Z-axis over elapsed time.")]
    DistanceZ,
    #[strum(message = "Magnitude of the two-dimensional horizontal advection velocity vector.")]
    PlanarVelocity,
    #[strum(message = "Magnitude of the two-dimensional horizontal advection displacement vector over elapsed time.")]
    PlanarDistance,
    #[strum(message = "Magnitude of the combined three-dimensional spatial velocity vector.")]
    SpatialVelocity,
    #[strum(message = "Magnitude of the combined three-dimensional spatial displacement vector over elapsed time.")]
    SpatialDistance,
    #[strum(message = "Geodetic compass heading (0° to 360° clockwise from North) of horizontal advection motion.")]
    MotionAzimuth,
    #[strum(message = "Three-dimensional trajectory pitch angle (-90° to +90°) relative to the horizontal plane.")]
    MotionInclination,

    #[strum(message = "A priori normalized innovation squared (NIS) tracker flagging unexplained geomorphic changes or noise anomalies.")]
    Nis,
    #[strum(message = "Localized a posteriori model-fit root mean squared error (RMSE).")]
    Rmse,
    #[strum(message = "A posteriori Kullback-Leibler divergence measuring informational entropy gained from the survey update.")]
    KLDivergence,
    #[strum(message = "Adaptive Yang covariance fading factor (0.0 to 1.0) scaling prior uncertainty during structural surface shifts.")]
    Alpha,
    #[strum(message = "Binary reset indicator (1.0 or 0.0) flagging cells where temporal continuity broke and state history was re-initialized.")]
    CatastrophicReset,
    #[strum(message = "Mahalanobis state discrepancy index quantifying structural jump between predicted prior and observed surfaces.")]
    StateDiscrepancy,
    #[strum(message = "Count of valid core-window observations contributing to the localized cell update.")]
    ValidObsCount,
    #[strum(message = "Gauss-Newton optimization iterations executed to resolve non-linear horizontal surface advection.")]
    IekfIterations,
}

impl GeomorphicParameter {
    /// ## Programmatic Dispatch
    /// 
    /// Maps abstract user layer options straight to function pointers.
    /// Operates with absolute zero runtime string comparisons, allocations, or branches.
    #[inline]
    pub fn resolve_execution_track(&self) -> LayerExecutionTrack {
        match self {

            // STATIC GROUND SURFACE PROPERTIES (`k_order = 0`, `integrate_dt = false`)
            GeomorphicParameter::Elevation => LayerExecutionTrack::StateSpace(|v| geometry::calculate_constant(v, 0, v.frame, false)),
            GeomorphicParameter::Gradient => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gradient_norm(v, 0, v.frame, false)),
            GeomorphicParameter::SlopeDeg => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gradient_angle_deg(v, 0, v.frame, false)),
            GeomorphicParameter::Aspect => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gradient_azimuth_deg(v, 0, v.frame, false)),
            GeomorphicParameter::Eastness => LayerExecutionTrack::StateSpace(|v| geometry::calculate_azimuth_sine(v, 0, v.frame, false)),
            GeomorphicParameter::Northness => LayerExecutionTrack::StateSpace(|v| geometry::calculate_azimuth_cosine(v, 0, v.frame, false)),

            // Geomorphometric convexity-positive sign convention (-1.0 * pure math curvature)
            GeomorphicParameter::PlanCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_contour_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::TangentialCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_tangential_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::ProfileCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_profile_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::GaussianCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gaussian_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::MeanCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_mean_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::DifferenceCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_normal_curvature_anisotropy(v, 0, v.frame, false)),
            GeomorphicParameter::UnsphereCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_deviatoric_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::AccumulationCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_normal_curvature_product(v, 0, v.frame, false)),
            GeomorphicParameter::RingCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_squared_torsion_invariant(v, 0, v.frame, false)),
            GeomorphicParameter::Rotor => LayerExecutionTrack::StateSpace(|v| geometry::calculate_streamline_torsion(v, 0, v.frame, false)),
            GeomorphicParameter::Laplacian => LayerExecutionTrack::StateSpace(|v| geometry::calculate_laplacian(v, 0, v.frame, false)),
            GeomorphicParameter::HorizontalExcessCurvature => LayerExecutionTrack::StateSpace(|v| {
                geometry::calculate_deviatoric_curvature(v, 0, v.frame, false) + geometry::calculate_normal_curvature_anisotropy(v, 0, v.frame, false)
            }),
            GeomorphicParameter::VerticalExcessCurvature => LayerExecutionTrack::StateSpace(|v| {
                geometry::calculate_deviatoric_curvature(v, 0, v.frame, false) - geometry::calculate_normal_curvature_anisotropy(v, 0, v.frame, false)
            }),
            GeomorphicParameter::ShapeIndex => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_shape_index(v, 0, v.frame, false)),
            GeomorphicParameter::TotalCurvatureInvariant => LayerExecutionTrack::StateSpace(|v| geometry::calculate_weingarten_frobenius_norm(v, 0, v.frame, false)),
            GeomorphicParameter::Curvedness => LayerExecutionTrack::StateSpace(|v| geometry::calculate_casorati_curvature(v, 0, v.frame, false)),
            GeomorphicParameter::TotalCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_hessian_component_sum(v, 0, v.frame, false)),
            GeomorphicParameter::TotalSquaredCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_hessian_unique_square_sum(v, 0, v.frame, false)),
            GeomorphicParameter::MinDerivativeCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_hessian_eigenvalue_max(v, 0, v.frame, false)),
            GeomorphicParameter::MaxDerivativeCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_hessian_eigenvalue_min(v, 0, v.frame, false)),
            GeomorphicParameter::SlopeSecondDerivative => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_gradient_directional_second_derivative(v, 0, v.frame, false)),
            GeomorphicParameter::ContourSecondDerivative => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_contour_directional_second_derivative(v, 0, v.frame, false)),
            GeomorphicParameter::HorizontalCurvatureDeflection => LayerExecutionTrack::StateSpace(|v| geometry::calculate_horizontal_curvature_deflection(v, 0, v.frame, false)),
            GeomorphicParameter::VerticalCurvatureDeflection => LayerExecutionTrack::StateSpace(|v| geometry::calculate_vertical_curvature_deflection(v, 0, v.frame, false)),
            
            // INSTANTANEOUS SPATIO-TEMPORAL RATES (`k_order = 1`, `integrate_dt = false`)
            GeomorphicParameter::SpatioTemporalGradient => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gradient_norm(v, 1, v.frame, false)),
            GeomorphicParameter::SpatioTemporalOrientation => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gradient_azimuth_deg(v, 1, v.frame, false)),
            GeomorphicParameter::SpatioTemporalProfileCurling => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_gradient_directional_second_derivative(v, 1, v.frame, false)),
            GeomorphicParameter::SpatioTemporalLaplacian => LayerExecutionTrack::StateSpace(|v| geometry::calculate_laplacian(v, 1, v.frame, false)),
            GeomorphicParameter::SpatioTemporalMinCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_hessian_eigenvalue_max(v, 1, v.frame, false)),
            GeomorphicParameter::SpatioTemporalMaxCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_hessian_eigenvalue_min(v, 1, v.frame, false)),

            // CUMULATIVE INTEGRATED DISPLACED MATTER (`k_order = 1`, `integrate_dt = true`)
            GeomorphicParameter::VolumetricDisplacement => LayerExecutionTrack::StateSpace(|v| morphodynamics::calculate_volumetric_displacement(v, v.frame)),
            GeomorphicParameter::DisplacedGaussianCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gaussian_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedMeanCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_mean_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedUnsphericity => LayerExecutionTrack::StateSpace(|v| geometry::calculate_deviatoric_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedShapeIndex => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_shape_index(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedCasorati => LayerExecutionTrack::StateSpace(|v| geometry::calculate_casorati_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedPlanCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_contour_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedTangentialCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_tangential_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedProfileCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_profile_curvature(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedDifferenceCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_normal_curvature_anisotropy(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedHorizontalExcessCurvature => LayerExecutionTrack::StateSpace(|v| {
                geometry::calculate_deviatoric_curvature(v, 1, v.frame, true) + geometry::calculate_normal_curvature_anisotropy(v, 1, v.frame, true)
            }),
            GeomorphicParameter::DisplacedVerticalExcessCurvature => LayerExecutionTrack::StateSpace(|v| {
                geometry::calculate_deviatoric_curvature(v, 1, v.frame, true) - geometry::calculate_normal_curvature_anisotropy(v, 1, v.frame, true)
            }),
            GeomorphicParameter::DisplacedAccumulationCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_normal_curvature_product(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedRingCurvature => LayerExecutionTrack::StateSpace(|v| geometry::calculate_squared_torsion_invariant(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedRotor => LayerExecutionTrack::StateSpace(|v| geometry::calculate_streamline_torsion(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedLaplacian => LayerExecutionTrack::StateSpace(|v| geometry::calculate_laplacian(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedMinDerivativeCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_hessian_eigenvalue_max(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedMaxDerivativeCurvature => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_hessian_eigenvalue_min(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedSlopeSecondDerivative => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_gradient_directional_second_derivative(v, 1, v.frame, true)),
            GeomorphicParameter::DisplacedContourSecondDerivative => LayerExecutionTrack::StateSpace(|v| -geometry::calculate_contour_directional_second_derivative(v, 1, v.frame, true)),

            // NON-LINEAR & CONTINUUM MORPHODYNAMICS
            GeomorphicParameter::AccelerationGradient => LayerExecutionTrack::StateSpace(|v| geometry::calculate_gradient_norm(v, 2, v.frame, false)),
            GeomorphicParameter::AspectDriftRate => LayerExecutionTrack::StateSpace(|v| morphodynamics::calculate_aspect_drift_rate(v, v.frame)),
            GeomorphicParameter::AspectAccelerationRate => LayerExecutionTrack::StateSpace(|v| morphodynamics::calculate_aspect_acceleration_rate(v, v.frame)),

            // SIGNIFICANCE PROBABILITIES (FIXED ORDER 1)
            GeomorphicParameter::TotalChangeProbability => LayerExecutionTrack::StateSpace(uncertainty::calculate_total_change_probability),
            GeomorphicParameter::ShapeChangeProbability => LayerExecutionTrack::StateSpace(uncertainty::calculate_shape_change_probability),
            GeomorphicParameter::VerticalDisplacementProbability => LayerExecutionTrack::StateSpace(uncertainty::calculate_vertical_displacement_probability),

            // STATIC TOPOGRAPHY UNCERTAINTY ROUTES (ORDER 0)
            GeomorphicParameter::StaticTotalEntropy => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_total_tier_entropy(v, 0)),
            GeomorphicParameter::StaticShapeEntropy => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_shape_tier_entropy(v, 0)),
            GeomorphicParameter::StaticConstantEntropy => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_constant_tier_entropy(v, 0)),
            GeomorphicParameter::StaticConstantShapeMutualInformation => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_constant_to_shape_cross_talk(v, 0)),
            GeomorphicParameter::StaticMaxSpectralUncertainty => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_max_spectral_tier_uncertainty(v, 0)),
            GeomorphicParameter::StaticIntraCouplingNorm => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_intra_tier_coupling_norm(v, 0)),

            // KINEMATIC DYNAMICS UNCERTAINTY ROUTES (ORDER 1)
            GeomorphicParameter::KinematicTotalEntropy => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_total_tier_entropy(v, 1)),
            GeomorphicParameter::KinematicShapeEntropy => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_shape_tier_entropy(v, 1)),
            GeomorphicParameter::KinematicConstantEntropy => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_constant_tier_entropy(v, 1)),
            GeomorphicParameter::KinematicConstantShapeMutualInformation => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_constant_to_shape_cross_talk(v, 1)),
            GeomorphicParameter::KinematicMaxSpectralUncertainty => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_max_spectral_tier_uncertainty(v, 1)),
            GeomorphicParameter::KinematicIntraCouplingNorm => LayerExecutionTrack::StateSpace(|v| uncertainty::calculate_intra_tier_coupling_norm(v, 1)),
            GeomorphicParameter::VerticalDisplacementUncertainty => LayerExecutionTrack::StateSpace(|v| {
                uncertainty::calculate_vertical_displacement_uncertainty(v, v.frame)
            }),
            GeomorphicParameter::VolumetricDisplacementUncertainty => LayerExecutionTrack::StateSpace(|v| {
                uncertainty::calculate_volumetric_displacement_uncertainty(v, v.frame)
            }),

            // NON-LOCAL VELOCITY TRACKING UNCERTAINTY
            GeomorphicParameter::PlanarVelocityEntropy => LayerExecutionTrack::StateSpace(uncertainty::calculate_planar_velocity_entropy),
            GeomorphicParameter::MaxSpectralVelocityUncertainty => LayerExecutionTrack::StateSpace(uncertainty::calculate_max_spectral_velocity_uncertainty),
            GeomorphicParameter::ErrorEllipseAzimuth => LayerExecutionTrack::StateSpace(uncertainty::calculate_error_ellipse_azimuth),

            // ADVECTION TRAJECTORIES & COUPLING
            GeomorphicParameter::DistanceX => LayerExecutionTrack::StateSpace(|v| non_local::calculate_vx(v, v.prob_weighted) * v.dt),
            GeomorphicParameter::DistanceY => LayerExecutionTrack::StateSpace(|v| non_local::calculate_vy(v, v.prob_weighted) * v.dt),
            GeomorphicParameter::DistanceZ => LayerExecutionTrack::StateSpace(|v| non_local::calculate_vz(v, v.prob_weighted) * v.dt),
            GeomorphicParameter::VelocityX => LayerExecutionTrack::StateSpace(|v| non_local::calculate_vx(v, v.prob_weighted)),
            GeomorphicParameter::VelocityY => LayerExecutionTrack::StateSpace(|v| non_local::calculate_vy(v, v.prob_weighted)),
            GeomorphicParameter::VelocityZ => LayerExecutionTrack::StateSpace(|v| non_local::calculate_vz(v, v.prob_weighted)),
            GeomorphicParameter::PlanarDistance => LayerExecutionTrack::StateSpace(|v| non_local::calculate_planar_velocity(v, v.prob_weighted) * v.dt),
            GeomorphicParameter::SpatialDistance => LayerExecutionTrack::StateSpace(|v| non_local::calculate_spatial_velocity(v, v.prob_weighted) * v.dt),
            GeomorphicParameter::PlanarVelocity => LayerExecutionTrack::StateSpace(|v| non_local::calculate_planar_velocity(v, v.prob_weighted)),
            GeomorphicParameter::SpatialVelocity => LayerExecutionTrack::StateSpace(|v| non_local::calculate_spatial_velocity(v, v.prob_weighted)),
            GeomorphicParameter::MotionAzimuth => LayerExecutionTrack::StateSpace(|v| non_local::calculate_motion_azimuth(v, v.prob_weighted)),
            GeomorphicParameter::MotionInclination => LayerExecutionTrack::StateSpace(|v| non_local::calculate_motion_inclination(v, v.prob_weighted)),

            // SYSTEM DIAGNOSTICS
            GeomorphicParameter::Nis => LayerExecutionTrack::Telemetry(telemetry::parse_nis),
            GeomorphicParameter::Rmse => LayerExecutionTrack::Telemetry(telemetry::parse_rmse),
            GeomorphicParameter::KLDivergence => LayerExecutionTrack::Telemetry(telemetry::parse_d_kl),
            GeomorphicParameter::Alpha => LayerExecutionTrack::Telemetry(telemetry::parse_alpha),
            GeomorphicParameter::CatastrophicReset => LayerExecutionTrack::Telemetry(telemetry::parse_catastrophic_reset),
            GeomorphicParameter::StateDiscrepancy => LayerExecutionTrack::Telemetry(telemetry::parse_state_discrepancy),
            GeomorphicParameter::ValidObsCount => LayerExecutionTrack::Telemetry(telemetry::parse_valid_obs_count),
            GeomorphicParameter::IekfIterations => LayerExecutionTrack::Telemetry(telemetry::parse_iekf_iterations),
        }
    }

    /// Helper method to output standardized lower-case file names
    pub fn to_file_name_string(&self) -> String {
        format!("{:?}", self).to_lowercase()
    }
}

/// Error type thrown when a user inputs an unrecognized layer string on the CLI
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownLayerError(pub String);

impl std::fmt::Display for UnknownLayerError {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Unrecognized geomorphic layer parameter: '{}'", self.0)
    }
}

impl std::error::Error for UnknownLayerError {}

impl GeomorphicParameter {
    /// Centralized Lax Registry String Parser
    pub fn from_string_lax(s: &str) -> Result<Self, UnknownLayerError> {
        let sanitized = s.to_lowercase().replace('_', "").trim().to_string();
        
        // Find the matching variant by evaluating the lowercase version of its structural name
        use strum::IntoEnumIterator;
        for layer in Self::iter() {
            if format!("{:?}", layer).to_lowercase() == sanitized {
                return Ok(layer);
            }
        }
        Err(UnknownLayerError(s.to_string()))
    }

    #[inline]
    pub fn category(&self) -> ParameterCategory {
        match self {
            // SURFACE GEOMETRY (0th, 1st, 2nd & 3rd Order Land-Surface Parameters)
            Self::Elevation
            | Self::Gradient
            | Self::SlopeDeg
            | Self::Aspect
            | Self::Eastness
            | Self::Northness
            | Self::PlanCurvature
            | Self::TangentialCurvature
            | Self::ProfileCurvature
            | Self::GaussianCurvature
            | Self::MeanCurvature
            | Self::DifferenceCurvature
            | Self::UnsphereCurvature
            | Self::AccumulationCurvature
            | Self::RingCurvature
            | Self::Rotor
            | Self::Laplacian
            | Self::HorizontalExcessCurvature
            | Self::VerticalExcessCurvature
            | Self::ShapeIndex
            | Self::TotalCurvatureInvariant
            | Self::Curvedness
            | Self::TotalCurvature
            | Self::TotalSquaredCurvature
            | Self::MinDerivativeCurvature
            | Self::MaxDerivativeCurvature
            | Self::SlopeSecondDerivative
            | Self::ContourSecondDerivative
            | Self::HorizontalCurvatureDeflection
            | Self::VerticalCurvatureDeflection => ParameterCategory::SurfaceGeometry,

            // ELEVATION & SHAPE RATES (Instantaneous Temporal Derivatives)
            Self::SpatioTemporalGradient
            | Self::SpatioTemporalOrientation
            | Self::SpatioTemporalProfileCurling
            | Self::SpatioTemporalMinCurvature
            | Self::SpatioTemporalMaxCurvature
            | Self::SpatioTemporalLaplacian
            | Self::AccelerationGradient
            | Self::AspectDriftRate
            | Self::AspectAccelerationRate => ParameterCategory::KinematicRates,

            // NET DISPLACEMENT & VOLUME (Time-Integrated Change Surface)
            Self::VolumetricDisplacement
            | Self::DisplacedGaussianCurvature
            | Self::DisplacedMeanCurvature
            | Self::DisplacedUnsphericity
            | Self::DisplacedShapeIndex
            | Self::DisplacedCasorati
            | Self::DisplacedPlanCurvature
            | Self::DisplacedTangentialCurvature
            | Self::DisplacedProfileCurvature
            | Self::DisplacedDifferenceCurvature
            | Self::DisplacedHorizontalExcessCurvature
            | Self::DisplacedVerticalExcessCurvature
            | Self::DisplacedAccumulationCurvature
            | Self::DisplacedRingCurvature
            | Self::DisplacedRotor
            | Self::DisplacedLaplacian
            | Self::DisplacedMinDerivativeCurvature
            | Self::DisplacedMaxDerivativeCurvature
            | Self::DisplacedSlopeSecondDerivative
            | Self::DisplacedContourSecondDerivative => ParameterCategory::IntegratedDisplacement,

            // 3D TRANSLATION & TRAJECTORY (Advection Vectors & Path Geometry)
            Self::VelocityX
            | Self::VelocityY
            | Self::VelocityZ
            | Self::DistanceX
            | Self::DistanceY
            | Self::DistanceZ
            | Self::PlanarVelocity
            | Self::PlanarDistance
            | Self::SpatialVelocity
            | Self::SpatialDistance
            | Self::MotionAzimuth
            | Self::MotionInclination => ParameterCategory::Advection,

            // CONTINUUM STRAIN & DEFORMATION (Tensor Invariants & Rigidity)

            // UNCERTAINTY & INFORMATION (Probabilities, Entropies & Error Ellipses)
            Self::TotalChangeProbability
            | Self::ShapeChangeProbability
            | Self::VerticalDisplacementProbability
            | Self::StaticTotalEntropy
            | Self::StaticShapeEntropy
            | Self::StaticConstantEntropy
            | Self::StaticConstantShapeMutualInformation
            | Self::StaticMaxSpectralUncertainty
            | Self::StaticIntraCouplingNorm
            | Self::KinematicTotalEntropy
            | Self::KinematicShapeEntropy
            | Self::KinematicConstantEntropy
            | Self::KinematicConstantShapeMutualInformation
            | Self::KinematicMaxSpectralUncertainty
            | Self::KinematicIntraCouplingNorm
            | Self::VerticalDisplacementUncertainty
            | Self::VolumetricDisplacementUncertainty
            | Self::PlanarVelocityEntropy
            | Self::MaxSpectralVelocityUncertainty
            | Self::ErrorEllipseAzimuth => ParameterCategory::Uncertainty,

            // FILTER DIAGNOSTICS (Sidecar Telemetry)
            Self::Nis
            | Self::Rmse
            | Self::KLDivergence
            | Self::Alpha
            | Self::CatastrophicReset
            | Self::StateDiscrepancy
            | Self::ValidObsCount
            | Self::IekfIterations => ParameterCategory::Telemetry,
        }
    }

    /// Declares valid reference frames, probability weighting support, and minimum state schema requirements.
    #[inline]
    pub fn capabilities(&self) -> ParameterCapabilities {
        const fn caps(
            supports_frame: bool,
            supports_prob_weighting: bool,
            min_polynomial_order: usize,
            min_kinematic_order: usize,
            requires_translation: bool,
        ) -> ParameterCapabilities {
            ParameterCapabilities {
                supports_frame,
                supports_prob_weighting,
                min_polynomial_order,
                min_kinematic_order,
                requires_translation,
            }
        }

        match self {
            // SURFACE GEOMETRY (`k_order = 0`, supports frame projection, never prob-weighted)
            Self::Elevation => caps(true, false, 0, 0, false),
            Self::Gradient
            | Self::SlopeDeg
            | Self::Aspect
            | Self::Eastness
            | Self::Northness => caps(true, false, 1, 0, false),

            Self::PlanCurvature
            | Self::TangentialCurvature
            | Self::ProfileCurvature
            | Self::GaussianCurvature
            | Self::MeanCurvature
            | Self::DifferenceCurvature
            | Self::UnsphereCurvature
            | Self::AccumulationCurvature
            | Self::RingCurvature
            | Self::Rotor
            | Self::Laplacian
            | Self::HorizontalExcessCurvature
            | Self::VerticalExcessCurvature
            | Self::ShapeIndex
            | Self::TotalCurvatureInvariant
            | Self::Curvedness
            | Self::TotalCurvature
            | Self::TotalSquaredCurvature
            | Self::MinDerivativeCurvature
            | Self::MaxDerivativeCurvature
            | Self::SlopeSecondDerivative
            | Self::ContourSecondDerivative => caps(true, false, 2, 0, false),

            Self::HorizontalCurvatureDeflection
            | Self::VerticalCurvatureDeflection => caps(true, false, 3, 0, false),

            // ELEVATION & SHAPE RATES (`k_order = 1` or `2`, supports frame + prob)
            Self::SpatioTemporalGradient
            | Self::SpatioTemporalOrientation => caps(true, true, 1, 1, false),

            Self::SpatioTemporalProfileCurling
            | Self::SpatioTemporalMinCurvature
            | Self::SpatioTemporalMaxCurvature
            | Self::SpatioTemporalLaplacian => caps(true, true, 2, 1, false),

            Self::AccelerationGradient => caps(true, true, 1, 2, false),
            Self::AspectDriftRate => caps(true, true, 1, 1, false),
            Self::AspectAccelerationRate => caps(true, false, 1, 2, false),

            // NET DISPLACEMENT & VOLUME (`k_order = 1` integrated by `dt`, frame + prob)
            Self::VolumetricDisplacement => caps(true, true, 0, 1, false),

            Self::DisplacedGaussianCurvature
            | Self::DisplacedMeanCurvature
            | Self::DisplacedUnsphericity
            | Self::DisplacedShapeIndex
            | Self::DisplacedCasorati
            | Self::DisplacedPlanCurvature
            | Self::DisplacedTangentialCurvature
            | Self::DisplacedProfileCurvature
            | Self::DisplacedDifferenceCurvature
            | Self::DisplacedHorizontalExcessCurvature
            | Self::DisplacedVerticalExcessCurvature
            | Self::DisplacedAccumulationCurvature
            | Self::DisplacedRingCurvature
            | Self::DisplacedRotor
            | Self::DisplacedLaplacian
            | Self::DisplacedMinDerivativeCurvature
            | Self::DisplacedMaxDerivativeCurvature
            | Self::DisplacedSlopeSecondDerivative
            | Self::DisplacedContourSecondDerivative => caps(true, true, 2, 1, false),
            
            // ADVECTION (3D translation vectors & path coupling)
            Self::VelocityX
            | Self::VelocityY
            | Self::DistanceX
            | Self::DistanceY
            | Self::PlanarVelocity
            | Self::PlanarDistance
            | Self::MotionAzimuth => caps(false, true, 0, 0, true),

            Self::VelocityZ
            | Self::DistanceZ => caps(true, true, 0, 1, false),

            Self::SpatialVelocity
            | Self::SpatialDistance
            | Self::MotionInclination => caps(true, true, 0, 1, true),

            // UNCERTAINTY & INFORMATION (Covariance & entropy diagnostics)
            Self::TotalChangeProbability
            | Self::ShapeChangeProbability
            | Self::VerticalDisplacementProbability => caps(false, false, 0, 1, false),

            Self::StaticTotalEntropy
            | Self::StaticShapeEntropy
            | Self::StaticConstantEntropy
            | Self::StaticConstantShapeMutualInformation
            | Self::StaticMaxSpectralUncertainty
            | Self::StaticIntraCouplingNorm => caps(false, false, 0, 0, false),

            Self::KinematicTotalEntropy
            | Self::KinematicShapeEntropy
            | Self::KinematicConstantEntropy
            | Self::KinematicConstantShapeMutualInformation
            | Self::KinematicMaxSpectralUncertainty
            | Self::KinematicIntraCouplingNorm => caps(false, false, 0, 1, false),


            Self::PlanarVelocityEntropy
            | Self::MaxSpectralVelocityUncertainty
            | Self::ErrorEllipseAzimuth => caps(false, false, 0, 0, true),

            Self::VerticalDisplacementUncertainty
            | Self::VolumetricDisplacementUncertainty => caps(true, false, 0, 1, false),

            // TELEMETRY
            Self::Nis
            | Self::Rmse
            | Self::KLDivergence
            | Self::Alpha
            | Self::CatastrophicReset
            | Self::StateDiscrepancy
            | Self::ValidObsCount
            | Self::IekfIterations => caps(false, false, 0, 0, false),
        }
    }
}
