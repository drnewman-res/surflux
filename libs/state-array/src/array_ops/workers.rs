use rayon::prelude::*;

use lightweight_statemodel::system_models::{SurfaceModelSchema};
use lightweight_statemodel::observation_models::{ObservationModel, DualApertureWindow, ApertureMode, ElevationSensorModel, LidarSensorModel, InsarSensorModel};
use lightweight_statemodel::lightweight_filter::LightweightKalmanFilter;
use lightweight_statemodel::workspace::FilterWorkspace;
use lightweight_statemodel::policies::{EstimationPolicy, NonLinearPolicy};
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::telemetry::TelemetryRecord;

use crate::state_io::state_mmap::{MemoryMappedStateArray, CellRecordStatus};
use crate::state_io::telemetry_mmap::MemoryMappedTelemetryArray;
use crate::observations::raster_window::SharedRasterData;
use crate::observations::lidar_window::SharedLidarData;
use crate::observations::insar_window::SharedInsarData;
use super::tracker::ArrayProcessingTracker;

/// # Spatial Intake Type Adapter
/// Encapsulates data streams
trait SpatialIntakeAdapter {
    type Sensor: ObservationModel;
    const IS_DYNAMIC: bool;
    const USES_SPATIAL_ADVECTION: bool;

    fn sensor(&self) -> &Self::Sensor;

    fn has_valid_origin(&self, cell_x: usize, cell_y: usize, center_x: f64, center_y: f64) -> bool;

    fn inner_capacity(&self, schema: &SurfaceModelSchema) -> usize;
    
    fn harvest_window(
        &self, 
        cell_x: usize, 
        cell_y: usize, 
        center_x: f64, 
        center_y: f64,
        aperture: ApertureMode,
        window: &mut DualApertureWindow
    );

    /// Computes the user-configured workspace allocation capacity
    fn initial_capacity(&self, schema: &SurfaceModelSchema) -> usize;
}

pub struct RasterIntake<'a> {
    pub raster: &'a SharedRasterData,
    pub sensor: &'a ElevationSensorModel,
    pub inner_radius: f64, // inner aperture
    pub outer_radius: f64, // concentric outer aperture
}

impl<'a> RasterIntake<'a> {
    /// Maps a state-array cell's world coordinates `(center_x, center_y)` to integer `(col, row)`
    /// indices inside `self.raster`, returning `None` if the cell lies outside the raster's extent.
    #[inline(always)]
    fn world_to_raster_indices(&self, center_x: f64, center_y: f64) -> Option<(usize, usize)> {
        let col = ((center_x - self.raster.left_anchor) / self.raster.pixel_width).round() as isize;
        let row = ((self.raster.top_anchor - center_y) / self.raster.pixel_height).round() as isize;

        if col >= 0
            && row >= 0
            && (col as usize) < self.raster.columns
            && (row as usize) < self.raster.rows
        {
            Some((col as usize, row as usize))
        } else {
            None
        }
    }
}

impl<'a> SpatialIntakeAdapter for RasterIntake<'a> {
    type Sensor = ElevationSensorModel;
    const IS_DYNAMIC: bool = false;
    const USES_SPATIAL_ADVECTION: bool = true;

    #[inline(always)]
    fn sensor(&self) -> &Self::Sensor {
        self.sensor
    }

    #[inline(always)]
    fn has_valid_origin(&self, _cell_x: usize, _cell_y: usize, center_x: f64, center_y: f64) -> bool {
        match self.world_to_raster_indices(center_x, center_y) {
            Some((r_col, r_row)) => self.raster.has_valid_origin(r_col, r_row),
            None => false,
        }
    }

    fn inner_capacity(&self, schema: &SurfaceModelSchema) -> usize {
        let ((min_dx, min_dy), _) = self.raster.metric_resolution_bounds();
        let rx = (self.inner_radius / min_dx).ceil() as usize;
        let ry = (self.inner_radius / min_dy).ceil() as usize;
        ((rx * 2 + 1) * (ry * 2 + 1)).max(schema.calculate_spatial_terms_count())
    }

    #[inline(always)]
    fn harvest_window(
        &self,
        _cell_x: usize,
        _cell_y: usize,
        center_x: f64,
        center_y: f64,
        aperture: ApertureMode,
        window: &mut DualApertureWindow,
    ) {
        let (r_col, r_row) = self
            .world_to_raster_indices(center_x, center_y)
            .expect("Fatal: Attempted to harvest raster window outside raster bounds.");

        self.raster
            .slice_observation_window(r_col, r_row, self.inner_radius, self.outer_radius, aperture, window)
            .expect("Fatal: Failed to slice raster window segment from disk storage.");
    }

    fn initial_capacity(&self, schema: &SurfaceModelSchema) -> usize {
        let radius = if schema.translation {
            self.outer_radius
        } else {
            self.inner_radius
        };
        let ((min_dx, min_dy), _) = self.raster.metric_resolution_bounds();
        let rx = (radius / min_dx).ceil() as usize;
        let ry = (radius / min_dy).ceil() as usize;
        (rx * 2 + 1) * (ry * 2 + 1)
    }
}

struct LidarIntake<'a> {
    pub lidar: &'a SharedLidarData,
    pub sensor: &'a LidarSensorModel,
    pub inner_radius: f64,
    pub outer_radius: f64,
}

impl<'a> SpatialIntakeAdapter for LidarIntake<'a> {
    type Sensor = LidarSensorModel;
    const IS_DYNAMIC: bool = true; // Activates shape resizing at compile-time
    const USES_SPATIAL_ADVECTION: bool = true;

    #[inline(always)]
    fn sensor(&self) -> &Self::Sensor { self.sensor }

    #[inline(always)]
    fn has_valid_origin(&self, _cx: usize, _cy: usize, center_x: f64, center_y: f64) -> bool {
        self.lidar.has_valid_origin(center_x, center_y, self.inner_radius)
    }

    fn inner_capacity(&self, schema: &SurfaceModelSchema) -> usize {
        schema.calculate_spatial_terms_count()
    }

    #[inline(always)]
    fn harvest_window(
        &self, 
        _cx: usize, 
        _cy: usize, 
        center_x: f64, 
        center_y: f64, 
        aperture: ApertureMode,
        window: &mut DualApertureWindow,
    ) {
        self.lidar.harvest_observation_window(
            center_x, center_y, self.inner_radius, self.outer_radius, aperture, window
        );
    }

    #[inline(always)]
    fn initial_capacity(&self, schema: &SurfaceModelSchema) -> usize {
        // Derives minimum solving capacity from the schema
        schema.calculate_spatial_terms_count()
    }
}

pub struct InSarIntake<'a> {
    pub insar: &'a SharedInsarData,
    pub sensor: &'a InsarSensorModel,
    pub inner_radius: f64,
    pub outer_radius: f64,
}

impl<'a> InSarIntake<'a> {
    #[inline(always)]
    fn world_to_raster_indices(&self, center_x: f64, center_y: f64) -> Option<(usize, usize)> {
        let raster = &self.insar.disp_raster;
        let col = ((center_x - raster.left_anchor) / raster.pixel_width).round() as isize;
        let row = ((raster.top_anchor - center_y) / raster.pixel_height).round() as isize;

        if col >= 0
            && row >= 0
            && (col as usize) < raster.columns
            && (row as usize) < raster.rows
        {
            Some((col as usize, row as usize))
        } else {
            None
        }
    }
}

impl<'a> SpatialIntakeAdapter for InSarIntake<'a> {
    type Sensor = InsarSensorModel;
    const IS_DYNAMIC: bool = false;
    const USES_SPATIAL_ADVECTION: bool = false;

    #[inline(always)]
    fn sensor(&self) -> &Self::Sensor {
        self.sensor
    }

    #[inline(always)]
    fn has_valid_origin(&self, _cell_x: usize, _cell_y: usize, center_x: f64, center_y: f64) -> bool {
        match self.world_to_raster_indices(center_x, center_y) {
            Some((r_col, r_row)) => self.insar.has_valid_origin(r_col, r_row),
            None => false,
        }
    }

    fn inner_capacity(&self, schema: &SurfaceModelSchema) -> usize {
        let ((min_dx, min_dy), _) = self.insar.metric_resolution_bounds();
        let rx = (self.inner_radius / min_dx).ceil() as usize;
        let ry = (self.inner_radius / min_dy).ceil() as usize;
        ((rx * 2 + 1) * (ry * 2 + 1)).max(schema.calculate_spatial_terms_count())
    }

    #[inline(always)]
    fn harvest_window(
        &self,
        _cell_x: usize,
        _cell_y: usize,
        center_x: f64,
        center_y: f64,
        aperture: ApertureMode,
        window: &mut DualApertureWindow,
    ) {
        let (r_col, r_row) = self
            .world_to_raster_indices(center_x, center_y)
            .expect("Fatal: Attempted to harvest InSAR window outside raster bounds.");

        self.insar
            .slice_observation_window(r_col, r_row, self.inner_radius, self.outer_radius, aperture, window)
            .expect("Fatal: Failed to slice InSAR window segment from memory storage.");
    }

    fn initial_capacity(&self, _schema: &SurfaceModelSchema) -> usize {
        // InSAR always updates via linear `ApertureMode::Inner`
        let ((min_dx, min_dy), _) = self.insar.metric_resolution_bounds();
        let rx = (self.inner_radius / min_dx).ceil() as usize;
        let ry = (self.inner_radius / min_dy).ceil() as usize;
        (rx * 2 + 1) * (ry * 2 + 1)
    }
}

struct CachedWorkerScratch {
    state_dim: usize,
    inner_cap: usize,
    outer_cap: usize,
    ws: FilterWorkspace,
    obs_window: DualApertureWindow,
    core_window: DualApertureWindow,
    current_cell: LightweightStateModel,
    model_ws: Box<dyn std::any::Any>,
}

thread_local! {
    static WORKER_SCRATCH: std::cell::RefCell<Option<CachedWorkerScratch>> =
        const { std::cell::RefCell::new(None) };
}

fn process_spatial_array_backend<I>(
    mut state_db: MemoryMappedStateArray,
    mut telemetry_db: MemoryMappedTelemetryArray,
    intake: I,
    policy: EstimationPolicy,
    non_linear_policy: NonLinearPolicy,
    q_poly: f64,
    q_velocity: f64,
    current_survey_timestamp_seconds: i64,
    tracker: ArrayProcessingTracker,
) -> Result<(), std::io::Error> 
where
    I: SpatialIntakeAdapter + Sync + Send,
    I::Sensor: ObservationModel<System = SurfaceModelSchema>,
    <I::Sensor as ObservationModel>::ModelWorkspace: 'static,
{
    let state_writer = state_db.concurrent_writer();
    let telemetry_writer = telemetry_db.concurrent_writer();

    let schema = state_db.header.extract_order_blueprint(); 
    let total_state_dim = schema.calculate_total_state_dimension();
    
    let sys_ref = &schema;
    let db_ref = &state_db;
    let intake_ref = &intake;

    let outer_scratch_rows = intake_ref.initial_capacity(&schema);
    let inner_scratch_rows = intake_ref.inner_capacity(&schema);

    // Replaced `.for_each_init(...)` with `.for_each(...)` backed by `WORKER_SCRATCH` TLS.
    // Every stolen Rayon task on the same OS thread reuses the exact same heap buffers with zero allocations.
    db_ref.header.row_major_indices().into_par_iter().for_each(|record_idx| {
        WORKER_SCRATCH.with(|tls_cell| {
            let mut slot = tls_cell.borrow_mut();

            let needs_init = match slot.as_ref() {
                None => true,
                Some(cached) => {
                    cached.state_dim != total_state_dim
                        || cached.inner_cap < inner_scratch_rows
                        || cached.outer_cap < outer_scratch_rows
                        || !cached.model_ws.is::<<I::Sensor as ObservationModel>::ModelWorkspace>()
                }
            };

            if needs_init {
                *slot = Some(CachedWorkerScratch {
                    state_dim: total_state_dim,
                    inner_cap: inner_scratch_rows,
                    outer_cap: outer_scratch_rows,
                    ws: FilterWorkspace::new(total_state_dim, inner_scratch_rows),
                    obs_window: DualApertureWindow::new_preallocated(outer_scratch_rows),
                    core_window: DualApertureWindow::new_preallocated(inner_scratch_rows),
                    current_cell: LightweightStateModel::from_schema(&schema),
                    model_ws: Box::new(intake_ref.sensor().create_model_workspace(inner_scratch_rows)),
                });
            }

            let cached = slot.as_mut().unwrap();
            let ws = &mut cached.ws;
            let obs_window = &mut cached.obs_window;
            let core_window = &mut cached.core_window;
            let current_cell = &mut cached.current_cell;
            let model_ws = cached
                .model_ws
                .downcast_mut::<<I::Sensor as ObservationModel>::ModelWorkspace>()
                .expect("Model workspace type mismatch");

            let (cell_x, cell_y) = db_ref.header.index_to_coord(record_idx);

            let center_world_x = db_ref.header.left_anchor + (cell_x as f64 * db_ref.header.spatial_resolution_x);
            let center_world_y = db_ref.header.top_anchor - (cell_y as f64 * db_ref.header.spatial_resolution_y);

            let aperture = if sys_ref.translation && I::USES_SPATIAL_ADVECTION {
                ApertureMode::Outer
            } else {
                ApertureMode::Inner
            };

            if !intake_ref.has_valid_origin(cell_x, cell_y, center_world_x, center_world_y) {
                tracker.inc_skipped();
                return;
            }

            // Harvest data from in-RAM survey first. If empty, skip before touching the .lsma file
            intake_ref.harvest_window(cell_x, cell_y, center_world_x, center_world_y, aperture, obs_window);

            let min_spatial_terms = sys_ref.calculate_spatial_terms_count();
            if obs_window.valid_count_core < min_spatial_terms {
                // Leave untouched on disk for empty NoData pages
                tracker.inc_skipped();
                return;
            }

            let current_core_count = ApertureMode::Inner.element_count(obs_window);
            if I::IS_DYNAMIC && ws.obs.h.nrows() < current_core_count {
                tracker.inc_matrix_resize();
                let buffered_capacity = (current_core_count as f64 * 1.2) as usize;
                *ws = FilterWorkspace::new(total_state_dim, buffered_capacity);
                *model_ws = intake_ref.sensor().create_model_workspace(buffered_capacity);
                *core_window = DualApertureWindow::new_preallocated(buffered_capacity);
                // Keep cached capacity metadata synchronized after dynamic resize
                cached.inner_cap = buffered_capacity;
            }

            match db_ref.read_cell_record(record_idx, current_cell) {
                CellRecordStatus::Uninitialized => {
                    if !intake_ref.sensor().can_initialize() {
                        tracker.inc_skipped(); // cannot initialize from rate observations
                        return;
                    }
                    // Cell has never been initialized (update_count == 0) -> run WLS hot-start
                    if LightweightKalmanFilter::initialize_state_via_wls(
                        current_cell, &schema, intake_ref.sensor(), obs_window, core_window, ApertureMode::Inner, ws, model_ws, policy.init_p_diag as f32, 
                    ).is_ok() {
                        state_writer.write_cell_record(record_idx, current_cell, current_survey_timestamp_seconds, 0.0, 1);
                        telemetry_writer.write_cell_telemetry(record_idx, TelemetryRecord::default());
                        tracker.inc_completed();
                    } else {
                        tracker.inc_convergence_failure();
                    }
                }

                CellRecordStatus::Active { update_count, timestamp: historic_timestamp_seconds, .. } => {
                    if current_survey_timestamp_seconds < historic_timestamp_seconds {
                        tracker.inc_skipped();
                        return;
                    }

                    let custom_cell_dt: f64 = sys_ref.time_scale.calculate_dt(
                        current_survey_timestamp_seconds,
                        historic_timestamp_seconds,
                    );

                    let _pred = LightweightKalmanFilter::predict(
                        current_cell, sys_ref, ws, q_poly, q_velocity,
                        obs_window.inner_radius, obs_window.outer_radius, custom_cell_dt,
                    );

                    let update_result = if schema.translation && I::USES_SPATIAL_ADVECTION {
                        LightweightKalmanFilter::update_with_translation(
                            current_cell, &schema, obs_window, core_window, intake_ref.sensor(),
                            &policy, &non_linear_policy, ws, model_ws, custom_cell_dt,
                        )
                    } else {
                        LightweightKalmanFilter::update(
                            current_cell, &schema, intake_ref.sensor(),
                            &policy, obs_window, core_window, ws, model_ws, custom_cell_dt
                        )
                    };

                    match update_result {
                        Ok(telemetry_record) => {
                            state_writer.write_cell_record(
                                record_idx,
                                current_cell,
                                current_survey_timestamp_seconds,
                                custom_cell_dt,
                                update_count.saturating_add(1),
                            );
                            telemetry_writer.write_cell_telemetry(record_idx, telemetry_record);
                            tracker.inc_completed(); 
                        }
                        Err(e) => {
                            println!("Warning: Spatial record index {} update failed. Error: {:?}", record_idx, e);
                            telemetry_writer.write_cell_telemetry(record_idx, TelemetryRecord::default());
                            tracker.inc_convergence_failure();
                        }
                    }
                }
            }
        });
    });

    state_db.update_last_survey_timestamp(current_survey_timestamp_seconds);
    telemetry_db.update_last_survey_timestamp(current_survey_timestamp_seconds);

    state_db.flush_to_disk()?;
    telemetry_db.flush_to_disk()?;

    Ok(())
}

pub struct BlockParallelWorkerPool;

impl BlockParallelWorkerPool {
    /// ## Parallel Grid Workers
    /// 
    /// Coordinates multi-threaded data streaming using the user-configured 
    /// inner and outer radii in units of cells.
    pub fn process_state_array_grid(
        state_db: MemoryMappedStateArray,
        telemetry_db: MemoryMappedTelemetryArray,
        raster_data: SharedRasterData,  
        sensor_model: ElevationSensorModel, 
        policy: EstimationPolicy,
        non_linear_policy: NonLinearPolicy,
        q_poly: f64,
        q_velocity: f64,
        current_survey_timestamp_seconds: i64,
        inner_radius: f64,
        outer_radius: f64,
        tracker: ArrayProcessingTracker,
    ) -> Result<(), std::io::Error> {
        let schema = state_db.header.extract_order_blueprint();

        // Outer bounds must envelop or equal inner bounds
        if outer_radius < inner_radius {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Outer radius cannot be smaller than the inner core radius.",
            ));
        }

        // Validate that our maximum exposed boundary satisfies the spatial polynomial rank footprint
        raster_data.verify_raster_policy_bounds(&schema, inner_radius)
            .map_err(|err_msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, err_msg))?;

        raster_data.verify_state_array_alignment(&state_db.header)?;

        // Pack both user-configured radii boundaries into the intake layer
        let intake = RasterIntake { 
            raster: &raster_data, 
            sensor: &sensor_model, 
            inner_radius, outer_radius,
        };

        process_spatial_array_backend(
            state_db, telemetry_db, intake, policy, 
            non_linear_policy, q_poly, q_velocity, 
            current_survey_timestamp_seconds, tracker,
        )
    }

    /// ## Parallel LiDAR Workers
    /// 
    /// Coordinates multi-threaded surface tracking across unstructured neighborhoods.
    pub fn process_state_array_lidar(
        state_db: MemoryMappedStateArray,
        telemetry_db: MemoryMappedTelemetryArray,
        lidar_data: SharedLidarData,  
        sensor_model: LidarSensorModel, 
        policy: EstimationPolicy,
        non_linear_policy: NonLinearPolicy,
        q_poly: f64,
        q_velocity: f64,
        current_survey_timestamp_seconds: i64,
        inner_search_radius: f64,
        outer_search_radius: f64,
        tracker: ArrayProcessingTracker,
    ) -> Result<(), std::io::Error> {
        // Outer context search radius must exceed inner search radius
        if outer_search_radius < inner_search_radius {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Outer context search radius cannot be smaller than the inner search radius.",
            ));
        }

        let intake = LidarIntake { 
            lidar: &lidar_data, 
            sensor: &sensor_model, 
            inner_radius: inner_search_radius, 
            outer_radius: outer_search_radius, 
        };
        
        process_spatial_array_backend(
            state_db, telemetry_db, intake, policy, 
            non_linear_policy, q_poly, q_velocity, 
            current_survey_timestamp_seconds, tracker
        )
    }

    /// ## Parallel InSAR Rate Workers
    ///
    /// Coordinates multi-threaded Line-of-Sight (LOS) displacement rate assimilation
    /// onto Layer 1 (`n_spatial..2*n_spatial`) vertical velocity polynomials.
    pub fn process_state_array_insar(
        state_db: MemoryMappedStateArray,
        telemetry_db: MemoryMappedTelemetryArray,
        insar_data: SharedInsarData,
        sensor_model: InsarSensorModel,
        policy: EstimationPolicy,
        non_linear_policy: NonLinearPolicy,
        q_poly: f64,
        q_velocity: f64,
        current_survey_timestamp_seconds: i64,
        inner_radius: f64,
        tracker: ArrayProcessingTracker,
    ) -> Result<(), std::io::Error> {
        let schema = state_db.header.extract_order_blueprint();

        SharedInsarData::verify_schema_compatibility(&schema)
            .map_err(|err_msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, err_msg))?;

        insar_data.verify_raster_policy_bounds(&schema, inner_radius)
            .map_err(|err_msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, err_msg))?;

        insar_data.verify_state_array_alignment(&state_db.header)?;

        let intake = InSarIntake {
            insar: &insar_data,
            sensor: &sensor_model,
            inner_radius,
            outer_radius: inner_radius,
        };

        process_spatial_array_backend(
            state_db, telemetry_db, intake, policy,
            non_linear_policy, q_poly, q_velocity,
            current_survey_timestamp_seconds, tracker,
        )
    }
}
