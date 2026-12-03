use rayon::prelude::*;

pub mod geotiff_io;
pub mod kernels;

pub use geotiff_io::RawGeoTiff;
pub use kernels::{StateSpaceFn, TelemetryFn, GeomorphicStateView, LayerExecutionTrack, ReferenceFrame};
pub use kernels::geomorphic_registry::{
    GeomorphicParameter, ParameterCategory, ParameterCapabilities, ExportRasterRequest,
};
pub use state_array::state_io::state_mmap::{MemoryMappedStateArray, CellRecordStatus};
pub use state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray;
use lightweight_statemodel::{LightweightStateModel, TimeScale};

/// Evaluates cell temporal health and enforces strict temporal forward movement
#[derive(Debug, Clone, Copy)]
pub struct SyncronizationGuard {
    pub current_survey_timestamp: i64,
    pub time_scale: TimeScale,
}

impl SyncronizationGuard {
    #[inline(always)]
    pub fn new(current_survey_timestamp: i64, time_scale: TimeScale) -> Self {
        Self {
            current_survey_timestamp,
            time_scale,
        }
    }

    /// Validates a cells history and computes its processing time step delta (dt).
    /// Returns `None` if the cell has been skipped, dropped, or contains uninitialized epochs.
    #[inline(always)]
    pub fn evaluate_cohort_and_dt(&self, cell_timestamp: i64, cell_last_dt: f64) -> Option<f64> {
        if cell_timestamp <= 0 || cell_timestamp != self.current_survey_timestamp {
            return None;
        }

        if cell_last_dt > 0.0 && cell_last_dt.is_finite() {
            Some(cell_last_dt)
        } else {
            None
        }
    }
}

// Cache GeomorphicWorkspace + LightweightStateModel in TLS across Rayon splits.
struct CachedAnalysisScratch {
    state_dim: usize,
    cell: LightweightStateModel,
    ws: std::cell::RefCell<crate::kernels::GeomorphicWorkspace>,
}

thread_local! { // drops the many small short-lived allocs by Rayon
    static ANALYSIS_SCRATCH: std::cell::RefCell<Option<CachedAnalysisScratch>> =
        const { std::cell::RefCell::new(None) };
}

// Main
pub fn run_posterior_geomorphometry_pipeline(
    state_db: &state_array::state_io::state_mmap::MemoryMappedStateArray,
    telemetry_db: &state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray, 
    mut output_tifs: Vec<RawGeoTiff>,
    requests: Vec<ExportRasterRequest>,    
    current_survey_timestamp: i64,
) -> Result<(), std::io::Error> {
    let total_layers_count = requests.len();
    
    if output_tifs.len() < total_layers_count {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Mismatched output TIF count: expected at least {}, got {}", total_layers_count, output_tifs.len())
        ));
    }

    let order = state_db.header.extract_order_blueprint();
    let width = state_db.header.grid_width as usize;
    let height = state_db.header.grid_height as usize;
    let res_x = state_db.header.spatial_resolution_x;
    let res_y = state_db.header.spatial_resolution_y;

    for (idx, tif) in output_tifs.iter().enumerate() {
        if tif.width != width || tif.height != height {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("TIF dimension mismatch at index {}: TIF is {}x{}, state array expects {}x{}", idx, tif.width, tif.height, width, height)
            ));
        }
    }

    let mut state_fns: Vec<(usize, StateSpaceFn, ReferenceFrame, bool)> = Vec::new();
    let mut telemetry_fns: Vec<(usize, TelemetryFn)> = Vec::new();

    for (idx, raw_req) in requests.iter().enumerate() {
        let req = ExportRasterRequest::new(raw_req.parameter, raw_req.frame, raw_req.prob_weighted);
        let caps = req.parameter.capabilities();

        if !caps.is_compatible_with_schema(&order) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Parameter '{:?}' requires schema (poly >= {}, kin >= {}, translation = {}), but state array has (poly = {}, kin = {}, translation = {}).",
                    req.parameter,
                    caps.min_polynomial_order,
                    caps.min_kinematic_order,
                    caps.requires_translation,
                    order.polynomial_order,
                    order.kinematic_order,
                    order.translation,
                ),
            ));
        }

        match req.parameter.resolve_execution_track() {
            LayerExecutionTrack::StateSpace(f) => {
                state_fns.push((idx, f, req.frame, req.prob_weighted));
            }
            LayerExecutionTrack::Telemetry(f) => {
                telemetry_fns.push((idx, f));
            }
        }
    }

    if total_layers_count == 0 {
        output_tifs.into_par_iter().try_for_each(|tif| tif.flush())?;
        return Ok(());
    }

    let sync_guard = SyncronizationGuard::new(current_survey_timestamp, order.time_scale);
    let total_dim = order.calculate_total_state_dimension();

    // Read tile dimensions
    let tile_w = output_tifs[0].tile_width;
    let tile_h = output_tifs[0].tile_height;

    // Stream 2D tiles `(x_off, y_off)` across arbitrary grid dimensions
    for y_off in (0..height).step_by(tile_h) {
        let active_h = (height - y_off).min(tile_h);

        for x_off in (0..width).step_by(tile_w) {
            let active_w = (width - x_off).min(tile_w);

            for tif in &mut output_tifs[..total_layers_count] {
                tif.reset_tile(active_w, active_h);
            }

            {
                let band_writer = crate::geotiff_io::ConcurrentRasterBandWriter::new(
                    &mut output_tifs[..total_layers_count],
                    active_w,
                    active_h,
                );

                (0..active_h).into_par_iter().for_each(|local_y| {
                    let y = y_off + local_y;
                    let row_start = y * width;

                    ANALYSIS_SCRATCH.with(|tls_cell| {
                        let mut slot = tls_cell.borrow_mut();
                        if slot.as_ref().map_or(true, |c| c.state_dim != total_dim) {
                            *slot = Some(CachedAnalysisScratch {
                                state_dim: total_dim,
                                cell: LightweightStateModel::from_schema(&order),
                                ws: std::cell::RefCell::new(crate::kernels::GeomorphicWorkspace::new(total_dim)),
                            });
                        }
                        let cached = slot.as_mut().unwrap();
                        let cell = &mut cached.cell;
                        let ws = &cached.ws;

                        for local_x in 0..active_w {
                            let x = x_off + local_x;
                            let record_idx = row_start + x;

                            let (cell_timestamp, cell_last_dt) = match state_db.read_cell_record(record_idx, cell) {
                                CellRecordStatus::Uninitialized => continue,
                                CellRecordStatus::Active { timestamp, last_dt, .. } => (timestamp, last_dt),
                            };

                            let Some(dt) = sync_guard.evaluate_cohort_and_dt(cell_timestamp, cell_last_dt) else {
                                continue;
                            };

                            for &(slot_idx, evaluate_fn, frame, prob_weighted) in &state_fns {
                                let view = GeomorphicStateView::new(
                                    cell, ws, order, dt, res_x, res_y, prob_weighted, frame,
                                );
                                unsafe {
                                    band_writer.row_slice_mut(slot_idx, local_y)[local_x] = evaluate_fn(&view) as f32;
                                }
                            }

                            if !telemetry_fns.is_empty() {
                                let telemetry_record = telemetry_db.read_cell_telemetry(record_idx);
                                for &(slot_idx, evaluate_fn) in &telemetry_fns {
                                    unsafe {
                                        band_writer.row_slice_mut(slot_idx, local_y)[local_x] =
                                            evaluate_fn(&telemetry_record) as f32;
                                    }
                                }
                            }
                        }
                    });
                });
            }

            // Write the completed tile across all N layers
            output_tifs[..total_layers_count]
                .par_iter_mut()
                .try_for_each(|tif| tif.write_tile(x_off, y_off, active_w, active_h))?;
        }
    }

    // Finalize TIFF IFD headers and close files
    output_tifs.into_par_iter().try_for_each(|tif| tif.flush())?;

    Ok(())
}