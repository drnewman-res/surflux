use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use ndarray;
use geotiff_writer;
use chrono::NaiveDateTime;
use nalgebra::DVector;
use tempfile::tempdir;

use lightweight_statemodel::lightweight_filter::LightweightKalmanFilter;
use lightweight_statemodel::workspace::FilterWorkspace;
use lightweight_statemodel::policies::{EstimationPolicy,  NonLinearPolicy};
use lightweight_statemodel::observation_models::{
    DualApertureWindow, ElevationSensorModel, LidarSensorModel, ObservationModel//, InsarSensorModel
};
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::system_models::{SurfaceModelSchema, TimeScale};

use state_array::array_ops::tracker::ArrayProcessingTracker;
use state_array::StateFileSpace;

use geomorphic_analysis::{ExportRasterRequest, GeomorphicParameter, ReferenceFrame};

use app_commands::{
    execute_analysis, execute_create, execute_update, CliTimeScale, CreateArgs, UpdateArgs, UpdateSourceGroup
};

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

fn seed_env(state_dim: usize, obs_count: usize) -> (SurfaceModelSchema, LightweightStateModel, FilterWorkspace) {
    let schema = SurfaceModelSchema {
        polynomial_order: 2,
        kinematic_order: 1,
        translation: true,
        time_scale: TimeScale::Days,
    };
    let mut model = LightweightStateModel::from_schema(&schema);
    model.x.fill(0.1);
    model.x[0] = 100.0;
    model.p.fill_with_identity();
    model.p *= 4.0;
    
    let ws = FilterWorkspace::new(state_dim, obs_count);
    (schema, model, ws)
}

fn build_1024_geotiff(path: &std::path::Path, time_offset: f64) {
    let dim = 1024usize;
    let mut data = ndarray::Array2::<f32>::zeros((dim, dim));
    for r in 0..dim {
        for c in 0..dim {
            data[[r, c]] = (100.0
                + 0.5 * ((c as f64 + time_offset) * 0.05).sin()
                + 0.3 * (r as f64 * 0.05).cos()) as f32;
        }
    }
    geotiff_writer::GeoTiffBuilder::new(dim as u32, dim as u32)
        .epsg(32610)
        .origin(0.0, 0.0)
        .pixel_scale(1.0, 1.0)
        .nodata("-32768")
        .write_2d(path, data.view())
        .unwrap();
}

fn main() {
    let _profiler = dhat::Profiler::builder().build();

    let state_dim = 14;
    let obs_count = 25;

    let (schema, mut model, mut ws) = seed_env(state_dim, obs_count);

    let mut measurements = DVector::zeros(obs_count);
    let mut coord_x = DVector::zeros(obs_count);
    let mut coord_y = DVector::zeros(obs_count);
    let mut grad_x = DVector::zeros(obs_count);
    let mut grad_y = DVector::zeros(obs_count);

    for i in 0..obs_count {
        let gx = (i % 5) as f64 - 2.0;
        let gy = (i / 5) as f64 - 2.0;
        coord_x[i] = gx;
        coord_y[i] = gy;
        grad_x[i] = 0.1 + 0.2 * gx + 0.1 * gy;
        grad_y[i] = 0.1 + 0.1 * gx + 0.2 * gy;
        measurements[i] =
            100.0 + 0.1 * gx + 0.1 * gy + 0.1 * gx * gx + 0.1 * gx * gy + 0.1 * gy * gy;
    }

    let core_indices: Vec<usize> = (0..obs_count).collect();
    let window = DualApertureWindow::new(
        measurements,
        grad_x,
        grad_y,
        coord_x,
        coord_y,
        DVector::from_element(obs_count, true),
        core_indices,
        2.5
    )
    .expect("Failed to initialize tracking window");

    let active_policy = EstimationPolicy {
        robust: true,
        k0: 2.0,
        adaptive: true,
        c0: 25.0,
        c1: Some(250.0),
        init_p_diag: 4.0,
        wls_anchored: false,
        fim_reset: false,
    };

    let nl_policy = NonLinearPolicy {
        max_iterations: 5,
        epsilon: 1e-4,
        lm_lambda: 1e-5,
    };

    let lidar_sensor = LidarSensorModel::new(0.0, 0.0, 0.5);
    let mut lidar_ws = lidar_sensor.create_model_workspace(obs_count);

    let raster_sensor = ElevationSensorModel::new(0.05, 0.05, 0.10, 10.0);
    let mut raster_ws = raster_sensor.create_model_workspace(obs_count);

    // let insar_sensor = InsarSensorModel::new(
    //     350.0, // Ascending heading (deg)
    //     35.0,  // Incidence angle (deg)
    //     0.002, // 2 mm LOS error
    //     0.0,   // Horizontal velocity explicitly tracked (schema.translation == true)
    //     15.0,  // 15 m SOAR atmospheric correlation length
    //     12.0,  // 12-day interferogram baseline
    // );
    // let mut insar_ws = insar_sensor.create_model_workspace(obs_count);

    let mut core_window = DualApertureWindow::new_preallocated(obs_count);

    let stats_before_hot_loop = dhat::HeapStats::get();

    for _ in 0..1_000 {
        let res_pred = LightweightKalmanFilter::predict(
            &mut model, &schema, &mut ws, 0.8, 0.8, 0.0, 0.0, 0.5
        );

        let _ = std::hint::black_box(res_pred);

        let res_lidar = LightweightKalmanFilter::update(
            &mut model,
            &schema,
            &lidar_sensor,
            &active_policy,
            &window,
            &mut core_window,
            &mut ws,
            &mut lidar_ws,
            1f64
        );
        let _ = std::hint::black_box(res_lidar);

        let res_raster = LightweightKalmanFilter::update(
            &mut model,
            &schema,
            &raster_sensor,
            &active_policy,
            &window,
            &mut core_window,
            &mut ws,
            &mut raster_ws,
            1f64
        );
        let _ = std::hint::black_box(res_raster);

        let res_iekf = LightweightKalmanFilter::update_with_translation(
            &mut model,
            &schema,
            &window,
            &mut core_window,
            &raster_sensor,
            &active_policy,
            &nl_policy,
            &mut ws,
            &mut raster_ws,
            0.8,
        );
        let _ = std::hint::black_box(res_iekf);

        // let res_insar = LightweightKalmanFilter::update(
        //     &mut model,
        //     &schema,
        //     &insar_sensor,
        //     &active_policy,
        //     &window,
        //     &mut core_window,
        //     &mut ws,
        //     &mut insar_ws,
        //     1f64
        // );
        // let _ = std::hint::black_box(res_insar);
    }

    model.x[0] = 5000.0;
    let res_recovery = LightweightKalmanFilter::update_with_translation(
        &mut model,
        &schema,
        &window,
        &mut core_window,
        &raster_sensor,
        &active_policy,
        &nl_policy,
        &mut ws,
        &mut raster_ws,
        0.8,
    );
    let _ = std::hint::black_box(res_recovery);

    let stats_after_hot_loop = dhat::HeapStats::get();
    let hot_loop_allocs = stats_after_hot_loop.total_blocks - stats_before_hot_loop.total_blocks;
    let hot_loop_bytes = stats_after_hot_loop.total_bytes - stats_before_hot_loop.total_bytes;

    println!(
        "Hot-loop heap delta: {} blocks, {} bytes",
        hot_loop_allocs, hot_loop_bytes
    );
    assert_eq!(
        hot_loop_allocs, 0,
        "Zero-allocation contract violated! Hot loop performed {} heap allocations ({} bytes).",
        hot_loop_allocs, hot_loop_bytes
    );

    // End-to-End Pipeline Memory Timeline (Demarcated by Command Stage)
    // Stage IDs:
    // 0 = Setup (Synthetic 1024x1024 GeoTIFF Generation & Linear Seed)
    // 1 = execute_create (14D WLS Hot-Start)
    // 2 = execute_update (12D Linear Kalman)
    // 3 = execute_update (14D Non-Linear IEKF)
    // 4 = execute_analysis (10 Weighted GeoTIFF Layers)
    let stage = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));

    let stage_bg = Arc::clone(&stage);
    let done_bg = Arc::clone(&done);

    let sampler = thread::spawn(move || {
        let file = File::create("dhat_memory_timeline.csv").expect("Failed to create CSV");
        let mut out = BufWriter::with_capacity(64 * 1024, file);
        writeln!(
            out,
            "elapsed_ms,stage_id,curr_heap_mb,peak_heap_mb,total_alloc_blocks"
        )
        .unwrap();

        let t0 = Instant::now();
        let mib = 1024.0 * 1024.0;

        while !done_bg.load(Ordering::Relaxed) {
            let stats = dhat::HeapStats::get();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let s = stage_bg.load(Ordering::Acquire);
            writeln!(
                out,
                "{:.2},{},{:.3},{:.3},{}",
                elapsed_ms,
                s,
                stats.curr_bytes as f64 / mib,
                stats.max_bytes as f64 / mib,
                stats.total_blocks,
            )
            .unwrap();
            thread::sleep(Duration::from_millis(5));
        }
        out.flush().unwrap();
    });

    // Generate synthetic 1024x1024 GeoTIFFs and seed
    stage.store(0, Ordering::Release);
    let dir = tempdir().unwrap();
    let total_cells = 1024usize * 1024usize;
    let tif_t0 = dir.path().join("survey_t0.tif");
    let tif_t1 = dir.path().join("survey_t1.tif");
    build_1024_geotiff(&tif_t0, 0.0);
    build_1024_geotiff(&tif_t1, 0.25);

    let t0_dt =
        NaiveDateTime::parse_from_str("2025-01-01T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();
    let t1_dt =
        NaiveDateTime::parse_from_str("2025-01-02T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();

    let prod_policy = EstimationPolicy {
        robust: true,
        k0: 2.5,
        adaptive: true,
        c0: 1.0,
        c1: None,
        init_p_diag: 10.0,
        wls_anchored: false,
        fim_reset: false,
    };

    // execute_create
    stage.store(1, Ordering::Release);
    let nl_state_path = dir.path().join("pipeline_14d.lsma");
    let nl_space = StateFileSpace::new(&nl_state_path);
    execute_create(
        0,
        nl_space.clone(),
        CreateArgs {
            input_raster: Some(tif_t0),
            input_lidar: None,
            poly_order: 2,
            kin_order: 1,
            translation: true,
            time_scale: CliTimeScale::Days,
            array_width: None,
            array_height: None,
            array_spacing: None,
            top_anchor: None,
            left_anchor: None,
            epsg_code: None,
            survey_time: t0_dt,
            init_p_diag: 10.0,
            sensor_err_x: 0.05,
            sensor_err_y: 0.05,
            sensor_err_z: 0.10,
            correlation_length: 0.0,
            search_radius: 1.5,
            context_radius: Some(2.5),
        },
        ArrayProcessingTracker::new(total_cells),
    )
    .expect("Stage 1 execute_create (14D) failed");

    // execute_update
    stage.store(2, Ordering::Release);
    execute_update(
        0,
        nl_space.clone(),
        None,
        UpdateArgs {
            source: UpdateSourceGroup::from_raster(tif_t1),
            insar_coherence: None,
            insar_coherence_floor: 0.3,
            insar_datum_offset: 0.0,
            insar_heading_deg: None,
            insar_incidence_deg: None,
            insar_ref_time: None,
            insar_unmodeled_horiz_err: 0.0,
            survey_time: t1_dt,
            search_radius: 1.5,
            context_radius: Some(2.5),
            spectral_variance_q: 0.5,
            velocity_variance_q: 0.5,
            max_iter: 5,
            epsilon: 1e-4,
            lm_lambda: 1e-5,
            robust: true,
            robust_k0: 2.5,
            adaptive: true,
            adaptive_c0: 1.0,
            adaptive_c1: None,
            wls_anchored: false,
            fim_reset: false,
            sensor_err_x: 0.05,
            sensor_err_y: 0.05,
            sensor_err_z: 0.10,
            correlation_length: 0.0,
        },
        prod_policy,
        nl_policy,
        ArrayProcessingTracker::new(total_cells),
    )
    .expect("Stage 2 execute_update (14D IEKF) failed");

    // execute_analysis (10 prob weighted layers)
    stage.store(3, Ordering::Release);
    let analysis_requests = vec![
        ExportRasterRequest::new(GeomorphicParameter::Elevation, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::SlopeDeg, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::GaussianCurvature, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::SpatioTemporalLaplacian, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::VolumetricDisplacement, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::TotalChangeProbability, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::PlanarVelocity, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::RingCurvature, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::Nis, ReferenceFrame::Eulerian, true),
        ExportRasterRequest::new(GeomorphicParameter::Rmse, ReferenceFrame::Eulerian, true),
    ];

    execute_analysis(0, nl_space.clone(), analysis_requests).expect("Stage 3 execute_analysis failed");

    // execute_export (Zarr)
    stage.store(4, Ordering::Release);
    let zarr_archive = dir.path().join("pipeline_14d.zarr");
    app_commands::execute_export(0, nl_space, zarr_archive).expect("Stage 4 execute_export failed");

    done.store(true, Ordering::Release);
    sampler.join().unwrap();
    println!("SUCCESS: Exported dhat_memory_timeline.csv");
}
