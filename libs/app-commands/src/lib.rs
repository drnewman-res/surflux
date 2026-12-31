use std::str::FromStr;
use std::path::{Path, PathBuf};
use clap::{Args, Subcommand, ValueEnum};
use chrono::NaiveDateTime;
use serde::{Serialize, Deserialize};

use lightweight_statemodel::system_models::{SurfaceModelSchema, TimeScale};
use lightweight_statemodel::policies::{EstimationPolicy, NonLinearPolicy};
use lightweight_statemodel::observation_models::{ElevationSensorModel, LidarSensorModel, InsarSensorModel};

use state_array::StateFileSpace;
use state_array::observations::raster_window::SharedRasterData;
use state_array::observations::lidar_window::SharedLidarData;
use state_array::observations::insar_window::SharedInsarData;
use state_array::array_ops::workers::BlockParallelWorkerPool;
use state_array::array_ops::tracker::ArrayProcessingTracker;

use geomorphic_analysis::{
    GeomorphicParameter, ExportRasterRequest, ReferenceFrame, RawGeoTiff,
};

use state_array_codecs::DataFormat;

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CliReferenceFrame {
    #[default]
    Eulerian,
    Lagrangian,
}

impl From<CliReferenceFrame> for ReferenceFrame {
    fn from(item: CliReferenceFrame) -> Self {
        match item {
            CliReferenceFrame::Eulerian => ReferenceFrame::Eulerian,
            CliReferenceFrame::Lagrangian => ReferenceFrame::Lagrangian,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CliTimeScale {
    Seconds,
    Minutes,
    Hours,
    #[default]
    Days,
    Weeks,
    Years,
}

impl From<CliTimeScale> for TimeScale {
    fn from(item: CliTimeScale) -> Self {
        match item {
            CliTimeScale::Seconds => TimeScale::Seconds,
            CliTimeScale::Minutes => TimeScale::Minutes,
            CliTimeScale::Hours => TimeScale::Hours,
            CliTimeScale::Days => TimeScale::Days,
            CliTimeScale::Weeks => TimeScale::Weeks,
            CliTimeScale::Years => TimeScale::Years,
        }
    }
}

#[derive(Args, Debug, Clone, Serialize, Deserialize)]
#[group(required = true, multiple = false)]
pub struct CreateSourceGroup {
    /// Path to a GeoTIFF Digital Elevation Model (DEM)
    #[arg(long)]
    pub input_raster: Option<PathBuf>,

    /// Path to a `.las` or `.laz` LiDAR point cloud
    #[arg(long)]
    pub input_lidar: Option<PathBuf>,
}

/// Mutually exclusive survey sources allowed for updating an existing state array (`Update`).
#[derive(Args, Debug, Clone, Serialize, Deserialize)]
#[group(required = true, multiple = false)]
pub struct UpdateSourceGroup {
    /// Path to a GeoTIFF Digital Elevation Model (DEM)
    #[arg(long)]
    pub input_raster: Option<PathBuf>,

    /// Path to a `.las` or `.laz` LiDAR point cloud
    #[arg(long)]
    pub input_lidar: Option<PathBuf>,

    /// Path to a Line-of-Sight (LOS) displacement GeoTIFF (in meters)
    #[arg(
        long,
        requires_all = ["insar_heading_deg", "insar_incidence_deg", "insar_ref_time"]
    )]
    pub input_insar: Option<PathBuf>,
}

impl UpdateSourceGroup {
    pub fn from_raster<P: Into<PathBuf>>(path: P) -> Self {
        Self {
            input_raster: Some(path.into()),
            input_lidar: None,
            input_insar: None,
        }
    }

    pub fn from_lidar<P: Into<PathBuf>>(path: P) -> Self {
        Self {
            input_raster: None,
            input_lidar: Some(path.into()),
            input_insar: None,
        }
    }

    pub fn from_insar<P: Into<PathBuf>>(path: P) -> Self {
        Self {
            input_raster: None,
            input_lidar: None,
            input_insar: Some(path.into()),
        }
    }
}

/// Typed representation of the active update source, eliminating unreachable `None` states.
pub enum ResolvedUpdateSource<'a> {
    Raster(&'a Path),
    Lidar(&'a Path),
    Insar(&'a Path),
}

impl UpdateSourceGroup {
    pub fn resolve(&self) -> Result<ResolvedUpdateSource<'_>, std::io::Error> {
        match (&self.input_raster, &self.input_lidar, &self.input_insar) {
            (Some(p), None, None) => Ok(ResolvedUpdateSource::Raster(p.as_path())),
            (None, Some(p), None) => Ok(ResolvedUpdateSource::Lidar(p.as_path())),
            
            (None, None, Some(_)) => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "InSAR input data is currently not supported and is under developement."
            )),
            //(None, None, Some(p)) => Ok(ResolvedUpdateSource::Insar(p.as_path())),

            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Exactly one mutually exclusive survey source (--input-raster, --input-lidar, or --input-insar) must be specified.",
            )),
        }
    }
}

#[derive(Args, Debug, Clone, Serialize, Deserialize)]
pub struct CreateArgs {
    #[arg(long, required_unless_present = "input_lidar")]
    pub input_raster: Option<PathBuf>,

    #[arg(long, required_unless_present = "input_raster")]
    pub input_lidar: Option<PathBuf>,

    #[arg(long, default_value_t = 2)]
    pub poly_order: usize,

    #[arg(long, default_value_t = 1)]
    pub kin_order: usize,

    #[arg(long, default_value_t = false)]
    pub translation: bool,

    #[arg(long, value_enum, default_value_t = CliTimeScale::Days)]
    pub time_scale: CliTimeScale,

    #[arg(long)]
    pub array_width: Option<u64>,

    #[arg(long)]
    pub array_height: Option<u64>,

    #[arg(long, short = 's', allow_negative_numbers = false)]
    pub array_spacing: Option<f64>,

    #[arg(long, allow_negative_numbers = true)]
    pub left_anchor: Option<f64>,

    #[arg(long, allow_negative_numbers = true)]
    pub top_anchor: Option<f64>,

    #[arg(long)]
    pub epsg_code: Option<u32>,

    #[arg(long, value_parser = parse_from_str_datetime)]
    pub survey_time: NaiveDateTime,

    #[arg(long, default_value_t = 10.0)]
    pub init_p_diag: f32,

    #[arg(long, default_value_t = 0.05)]
    pub sensor_err_x: f64,

    #[arg(long, default_value_t = 0.05)]
    pub sensor_err_y: f64,

    #[arg(long, default_value_t = 0.10)]
    pub sensor_err_z: f64,

    #[arg(long, default_value_t = 0.0)]
    pub correlation_length: f64,

    #[arg(long, short = 'r', default_value_t = 1.5)]
    pub search_radius: f64,

    #[arg(long)]
    pub context_radius: Option<f64>,
}

#[derive(Args, Debug, Clone, Serialize, Deserialize)]
pub struct UpdateArgs {
    #[command(flatten)]
    pub source: UpdateSourceGroup,

    /// Optional co-registered interferometric coherence GeoTIFF ([0.0, 1.0])
    #[arg(long, requires = "input_insar")]
    pub insar_coherence: Option<PathBuf>,

    /// Minimum coherence threshold [0.0, 1.0] below which pixels are masked out
    #[arg(long, default_value_t = 0.3)]
    pub insar_coherence_floor: f64,

    /// Constant datum offset (in meters) subtracted from valid displacement pixels
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub insar_datum_offset: f64,

    /// Satellite flight azimuth clockwise from North in degrees (e.g., ~350 Asc, ~190 Desc; 0 for vertical ortho)
    #[arg(long, allow_negative_numbers = true)]
    pub insar_heading_deg: Option<f64>,

    /// Radar incidence angle from vertical nadir in degrees (0.0 for pre-decomposed vertical ortho rasters)
    #[arg(long)]
    pub insar_incidence_deg: Option<f64>,

    /// Reference/earlier acquisition timestamp (YYYY-MM-DDTHH:MM:SS); secondary epoch uses --survey-time
    #[arg(long, value_parser = parse_from_str_datetime)]
    pub insar_ref_time: Option<NaiveDateTime>,

    /// Unmodeled horizontal velocity 1-sigma prior (m / TimeScale) added to R when --translation is disabled
    #[arg(long, default_value_t = 0.005)]
    pub insar_unmodeled_horiz_err: f64,

    #[arg(long, value_parser = parse_from_str_datetime)]
    pub survey_time: NaiveDateTime,

    #[arg(long, short = 'r', default_value_t = 1.5)]
    pub search_radius: f64,

    #[arg(long)]
    pub context_radius: Option<f64>,

    #[arg(long, default_value_t = 1.0)]
    pub spectral_variance_q: f64,

    #[arg(long, default_value_t = 1.0)]
    pub velocity_variance_q: f64,

    #[arg(long, default_value_t = 7)]
    pub max_iter: usize,

    #[arg(long, default_value_t = 1e-4)]
    pub epsilon: f64,

    #[arg(long, default_value_t = 1e-5)]
    pub lm_lambda: f64,

    #[arg(long, default_value_t = true)]
    pub robust: bool,

    #[arg(long, default_value_t = 2.5)]
    pub robust_k0: f32,

    #[arg(long, default_value_t = true)]
    pub adaptive: bool,

    #[arg(long, default_value_t = 1.0)]
    pub adaptive_c0: f32,

    #[arg(long)]
    pub adaptive_c1: Option<f32>,

    #[arg(long, default_value_t = false)]
    pub wls_anchored: bool,

    #[arg(long, default_value_t = false)]
    pub fim_reset: bool,

    #[arg(long, default_value_t = 0.05)]
    pub sensor_err_x: f64,

    #[arg(long, default_value_t = 0.05)]
    pub sensor_err_y: f64,

    #[arg(long, default_value_t = 0.10)]
    pub sensor_err_z: f64,

    #[arg(long, default_value_t = 0.0)]
    pub correlation_length: f64,
}

#[derive(Subcommand, Debug, Clone)]
pub enum SharedCommand {
    /// Initialize a new state array file
    Create {
        #[arg(long, short = 'o')]
        output_state_file: PathBuf,
        
        #[command(flatten)]
        args: CreateArgs,
    },

    /// Assimilate incoming survey data into an existing state array file
    Update {
        #[arg(long, short = 'i')]
        input_state_file: PathBuf,

        #[arg(long, short = 'o')]
        output_state_file: Option<PathBuf>,
        
        #[command(flatten)]
        args: UpdateArgs,
    },

    /// Analyze and from an exsiting state array file and execute
    Analyze {
        #[arg(long, short = 'i')]
        input_state_file: PathBuf,
        
        /// Parameter specs: `<Parameter>[:eulerian|lagrangian][:weighted|raw]`
        #[arg(long, short = 'p', visible_alias = "layers", num_args = 1.., required = true)]
        parameters: Vec<ParameterSpec>,

        #[arg(long, value_enum, default_value_t = CliReferenceFrame::Eulerian)]
        frame: CliReferenceFrame,
        
        #[arg(long, default_value_t = false)]
        prob_weighted: bool,
    },

    /// Reconstruct a new state array file from an external data format
    Import {
        #[arg(long, short = 'o')]
        output_state_file: PathBuf,
        
        #[arg(long, short = 'i')]
        input_archive: PathBuf,
    },

    /// Export an existing state array file out to an external data format
    Export {
        #[arg(long, short = 'i')]
        input_state_file: PathBuf,
        
        #[arg(long, short = 'o')]
        output_archive: PathBuf,
    },

    #[command(name = "list-formats")]
    ListFormats,
    #[command(name = "list-layers")]
    ListLayers,
}

fn parse_from_str_datetime(s: &str) -> Result<NaiveDateTime, String> {
    NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S")
        .map_err(|e| format!("Invalid date-time format! Enforce YYYY-MM-DDTHH:MM:SS. Error: {:?}", e))
}

pub fn configure_global_runtime_pool(threads: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Only build if Rayon ppol hasnt spun up yet
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    Ok(())
}

pub fn execute_create(
    _verbose: u8,
    file_space: state_array::StateFileSpace,
    args: CreateArgs,
    tracker: ArrayProcessingTracker,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let schema = SurfaceModelSchema {
        polynomial_order: args.poly_order,
        kinematic_order: args.kin_order,
        translation: args.translation,
        time_scale: TimeScale::from(args.time_scale),
    };

    let survey_timestamp: i64 = args.survey_time.and_utc().timestamp();
    file_space.ensure_directories_exist()?;

    if let Some(ref raster_path) = args.input_raster {
        let raster_wrapper = SharedRasterData::open_geotiff(raster_path)?;

        let grid_width = args.array_width.unwrap_or(raster_wrapper.columns as u64);
        let grid_height = args.array_height.unwrap_or(raster_wrapper.rows as u64);
        let spacing_x = args.array_spacing.unwrap_or(raster_wrapper.pixel_width);
        let spacing_y = args.array_spacing.unwrap_or(raster_wrapper.pixel_height);
        let left_anchor = args.left_anchor.unwrap_or(raster_wrapper.left_anchor);
        let top_anchor = args.top_anchor.unwrap_or(raster_wrapper.top_anchor);
        let epsg_code = args.epsg_code.unwrap_or(raster_wrapper.epsg_code);

        if grid_width == 0 || grid_height == 0 || spacing_x <= 0.0 || spacing_y <= 0.0 {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "State array dimensions and cell spacing must be strictly positive.",
            )));
        }

        let state_db = state_array::MemoryMappedStateArray::create_new(
            &file_space.state_path, grid_width, grid_height, schema, survey_timestamp,
            spacing_x, spacing_y, left_anchor, top_anchor, epsg_code,
            args.init_p_diag,
        )?;

        let telemetry_db = state_array::MemoryMappedTelemetryArray::create_new(
            file_space.telemetry_path(),
            &state_db.header,
        )?;

        let outer_radius_meters = args.context_radius.unwrap_or(args.search_radius);
        let sensor = ElevationSensorModel::new(args.sensor_err_x, args.sensor_err_y, args.sensor_err_z, args.correlation_length);

        BlockParallelWorkerPool::process_state_array_grid(
            state_db, telemetry_db, raster_wrapper, sensor,
            EstimationPolicy::default(), NonLinearPolicy::default(),
            0.0, 0.0, survey_timestamp, 
            args.search_radius, outer_radius_meters, tracker
        )?;
    } else if let Some(ref lidar_path) = args.input_lidar {
        let grid_width = args.array_width.ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "--array-width is mandatory when initializing from LiDAR.")
        })?;
        let grid_height = args.array_height.ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "--array-height is mandatory when initializing from LiDAR.")
        })?;
        let array_spacing = args.array_spacing.ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "--array-spacing is mandatory when initializing from LiDAR.")
        })?;

        if grid_width == 0 || grid_height == 0 || array_spacing <= 0.0 {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "State array dimensions and cell spacing must be strictly positive.",
            )));
        }

        let lidar_wrapper = SharedLidarData::open_las(lidar_path)?;
        let left_anchor = args.left_anchor.unwrap_or(lidar_wrapper.left_anchor);
        let top_anchor = args.top_anchor.unwrap_or(lidar_wrapper.top_anchor);
        let epsg_code = args.epsg_code.unwrap_or(lidar_wrapper.epsg_code);

        let state_db = state_array::MemoryMappedStateArray::create_new(
            &file_space.state_path, grid_width, grid_height, schema, survey_timestamp,
            array_spacing, array_spacing, left_anchor, top_anchor, epsg_code,
            args.init_p_diag,
        )?;

        let telemetry_db = state_array::MemoryMappedTelemetryArray::create_new(
            file_space.telemetry_path(),
            &state_db.header,
        )?;

        let sensor = LidarSensorModel::new(args.sensor_err_x, args.sensor_err_y, args.sensor_err_z);

        BlockParallelWorkerPool::process_state_array_lidar(
            state_db, telemetry_db, lidar_wrapper, sensor,
            EstimationPolicy::default(), NonLinearPolicy::default(),
            0.0, 0.0, survey_timestamp, 
            args.search_radius, args.context_radius.unwrap_or(args.search_radius), tracker
        )?;
    } else {
        return Err(Box::new(std::io::Error::new(std::io::ErrorKind::InvalidInput, "No valid survey source attached.")));
    }

    Ok(())
}

pub fn execute_update(
    _verbose: u8,
    file_space: state_array::StateFileSpace,
    output_state_file: Option<PathBuf>,
    args: UpdateArgs,
    policy: EstimationPolicy,
    non_linear_policy: NonLinearPolicy,
    tracker: ArrayProcessingTracker,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let target_space = file_space.resolve_update_space(output_state_file)?;
    let (state_db, telemetry_db) = target_space.open()?;

    let outer_radius_meters = args.context_radius.unwrap_or(args.search_radius);
    let survey_timestamp = args.survey_time.and_utc().timestamp();
    
    if survey_timestamp <= state_db.header.last_survey_timestamp {
        return Err(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Chronological inversion rejected! Timeframe must be after previous record entry.")
        )));
    }

    match args.source.resolve()? {
        ResolvedUpdateSource::Raster(raster_path) => {
            let raster_wrapper = SharedRasterData::open_geotiff(raster_path)?;
            let sensor = ElevationSensorModel::new(
                args.sensor_err_x,
                args.sensor_err_y,
                args.sensor_err_z,
                args.correlation_length,
            );

            BlockParallelWorkerPool::process_state_array_grid(
                state_db, telemetry_db, raster_wrapper, sensor, policy, non_linear_policy,
                args.spectral_variance_q, args.velocity_variance_q,
                survey_timestamp,
                args.search_radius, outer_radius_meters, tracker,
            )?;
        }
        ResolvedUpdateSource::Lidar(lidar_path) => {
            let lidar_wrapper = SharedLidarData::open_las(lidar_path)?;
            let sensor = LidarSensorModel::new(
                args.sensor_err_x,
                args.sensor_err_y,
                args.sensor_err_z,
            );

            BlockParallelWorkerPool::process_state_array_lidar(
                state_db, telemetry_db, lidar_wrapper, sensor, policy, non_linear_policy,
                args.spectral_variance_q, args.velocity_variance_q,
                survey_timestamp,
                args.search_radius, outer_radius_meters, tracker,
            )?;
        }
        ResolvedUpdateSource::Insar(insar_path) => {
            let schema = state_db.header.extract_order_blueprint();
            let heading_deg = args.insar_heading_deg.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "--insar-heading-deg is required for InSAR updates.")
            })?;
            let incidence_deg = args.insar_incidence_deg.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "--insar-incidence-deg is required for InSAR updates.")
            })?;
            let ref_dt = args.insar_ref_time.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "--insar-ref-time is required for InSAR updates.")
            })?;
            let ref_timestamp = ref_dt.and_utc().timestamp();

            let unmodeled_horiz = if schema.translation {
                0.0
            } else {
                args.insar_unmodeled_horiz_err
            };

            let sensor = InsarSensorModel::from_timestamps(
                heading_deg,
                incidence_deg,
                args.sensor_err_z,
                unmodeled_horiz,
                args.correlation_length,
                ref_timestamp,
                survey_timestamp,
                schema.time_scale,
            )
            .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;

            let insar_wrapper = SharedInsarData::open_geotiff(
                insar_path,
                args.insar_coherence.as_deref(),
                args.insar_coherence_floor,
                args.insar_datum_offset,
            )?;

            BlockParallelWorkerPool::process_state_array_insar(
                state_db,
                telemetry_db,
                insar_wrapper,
                sensor,
                policy,
                non_linear_policy,
                args.spectral_variance_q,
                args.velocity_variance_q,
                survey_timestamp,
                args.search_radius,
                tracker,
            )?;
        }
    }
    Ok(())
}

pub fn execute_analysis(
    _verbose: u8,
    file_space: state_array::StateFileSpace,
    requests: Vec<ExportRasterRequest>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (state_db, telemetry_db) = file_space.open()?;

    let header = &state_db.header;
    let width = header.grid_width as usize;
    let height = header.grid_height as usize;
    let mut output_tifs = Vec::with_capacity(requests.len());

    let out_dir = file_space.state_path.parent().unwrap_or_else(|| Path::new("."));

    for raw_req in &requests {
        let req = ExportRasterRequest::new(raw_req.parameter, raw_req.frame, raw_req.prob_weighted);
        let file_name = format!("{}_analysis.tif", req.to_file_name_stem());
        let target_path = out_dir.join(&file_name);

        output_tifs.push(RawGeoTiff::create(
            target_path,
            width,
            height,
            header.left_anchor,
            header.top_anchor,
            header.spatial_resolution_x,
            header.spatial_resolution_y,
            header.epsg_code,
            -32_768.0,
        )?);
    }

    geomorphic_analysis::run_posterior_geomorphometry_pipeline(
        &state_db,
        &telemetry_db,
        output_tifs,
        requests,
        header.last_survey_timestamp,
    )?;
    Ok(())
}

pub fn execute_import(
    _verbose: u8,
    file_space: StateFileSpace,
    input_archive: PathBuf,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    file_space.ensure_directories_exist()?;

    DataFormat::import_by_extension(
        &file_space.state_path, 
        &file_space.telemetry_path(), 
        &input_archive
    )?;

    Ok(())
}

pub fn execute_export(
    _verbose: u8,
    file_space: StateFileSpace,
    output_archive: PathBuf,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Verify that the baseline input state file exists before reading
    if !file_space.state_path.exists() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Baseline matrix file not found: {:?}", file_space.state_path)
        ).into());
    }

    if let Some(parent) = output_archive.parent() {
        std::fs::create_dir_all(parent)?;
    }

    DataFormat::export_by_extension(
        &file_space.state_path, 
        &file_space.telemetry_path(), 
        &output_archive
    )?;

    Ok(())
}

/// ## Flexible CLI Parameter Specification
/// Parses `<Parameter>[:<modifier>[:<modifier>]]` tokens from the CLI.
/// Supported modifiers (case-insensitive, order-independent after parameter name):
/// - Frame: `eulerian` | `eul`, `lagrangian` | `lag`
/// - Weighting: `weighted` | `w`, `raw` | `unweighted`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterSpec {
    pub parameter: GeomorphicParameter,
    pub frame_override: Option<ReferenceFrame>,
    pub weighted_override: Option<bool>,
}

impl ParameterSpec {
    #[inline]
    pub fn resolve(self, default_frame: ReferenceFrame, default_weighted: bool) -> ExportRasterRequest {
        ExportRasterRequest::new(
            self.parameter,
            self.frame_override.unwrap_or(default_frame),
            self.weighted_override.unwrap_or(default_weighted),
        )
    }
}

impl FromStr for ParameterSpec {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut parts = s.split(':').map(str::trim).filter(|part| !part.is_empty());

        let param_token = parts
            .next()
            .ok_or_else(|| "Empty parameter specification".to_string())?;

        let parameter = GeomorphicParameter::from_string_lax(param_token)
            .map_err(|e| e.to_string())?;

        let mut frame_override: Option<ReferenceFrame> = None;
        let mut weighted_override: Option<bool> = None;

        for modifier in parts {
            match modifier.to_ascii_lowercase().as_str() {
                "eulerian" | "eul" => {
                    if frame_override.replace(ReferenceFrame::Eulerian).is_some() {
                        return Err(format!("Duplicate frame modifier in '{}'", s));
                    }
                }
                "lagrangian" | "lag" => {
                    if frame_override.replace(ReferenceFrame::Lagrangian).is_some() {
                        return Err(format!("Duplicate frame modifier in '{}'", s));
                    }
                }
                "weighted" | "w" | "prob" => {
                    if weighted_override.replace(true).is_some() {
                        return Err(format!("Duplicate weighting modifier in '{}'", s));
                    }
                }
                "raw" | "unweighted" | "u" => {
                    if weighted_override.replace(false).is_some() {
                        return Err(format!("Duplicate weighting modifier in '{}'", s));
                    }
                }
                unknown => {
                    return Err(format!(
                        "Unknown modifier '{}' in '{}'. Expected: eulerian, lagrangian, weighted, or raw.",
                        unknown, s
                    ));
                }
            }
        }

        Ok(Self {
            parameter,
            frame_override,
            weighted_override,
        })
    }
}
