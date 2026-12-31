use std::hint::black_box;
use std::time::Duration;
use chrono::NaiveDateTime;
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use tempfile::tempdir;

use lightweight_statemodel::policies::{EstimationPolicy, NonLinearPolicy};

use state_array::array_ops::tracker::ArrayProcessingTracker;
use state_array::state_io::state_mmap::MemoryMappedStateArray;
use state_array::StateFileSpace;

use geomorphic_analysis::{
    GeomorphicParameter, ExportRasterRequest, ReferenceFrame
};

use app_commands::{
    execute_analysis, execute_create, execute_update, execute_import, execute_export, 
    CliTimeScale, CreateArgs, UpdateArgs, UpdateSourceGroup
};

fn build_1024_geotiff(path: &std::path::Path, time_offset: f64) {
    build_synthetic_geotiff(path, 1024, time_offset);
}

fn bench_macro_cli_workflows(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let grid_dim = 1024u64;
    let total_cells = grid_dim * grid_dim; // 1048576 cells

    let num_epochs = 20usize;
    let epoch_tifs: Vec<std::path::PathBuf> = (0..num_epochs)
        .map(|epoch| {
            let path = dir.path().join(format!("survey_t{}.tif", epoch));
            build_1024_geotiff(&path, (epoch as f64) * 0.25);
            path
        })
        .collect();

    let t0_dt = NaiveDateTime::parse_from_str("2025-01-01T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();
    let _t1_dt = NaiveDateTime::parse_from_str("2025-01-02T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();

    let prod_policy = EstimationPolicy {
        robust: true,
        k0: 2.5,
        adaptive: true,
        c0: 1.0,
        c1: None,//Some(3.0),
        init_p_diag: 10.0,
        wls_anchored:false,
        fim_reset:false,
    };

    let nl_policy = NonLinearPolicy {
        max_iterations: 5,
        epsilon: 1e-4,
        lm_lambda: 1e-5,
    };

    let mut group = c.benchmark_group("Macro_CLI_Workflows_1024x1024");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(12));
    group.throughput(Throughput::Elements(total_cells));

    // execute_create (ingestion + WLS init)
    group.bench_function("1_execute_create_raster_1024x1024", |b| {
        let mut iter_id = 0usize;
        b.iter_with_setup(
            || {
                iter_id += 1;
                let state_path = dir.path().join(format!("create_{}.lsma", iter_id));
                let file_space = StateFileSpace::new(&state_path);
                let args = CreateArgs {
                    input_raster: Some(epoch_tifs[0].clone()),
                    input_lidar: None,
                    poly_order: 2,
                    kin_order: 1,
                    translation: false,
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
                };
                let tracker = ArrayProcessingTracker::new(total_cells as usize);
                (file_space, args, tracker, state_path)
            },

            |(file_space, args, tracker, state_path)| {
                execute_create(0, file_space, args, tracker).expect("execute_create failed");
                let _ = std::fs::remove_file(&state_path);
                let _ = std::fs::remove_file(state_path.with_extension("ltma"));
            },
        );
    });

    // Seed a linear DB once for Update + Analysis benchmarks
    let linear_state_path = dir.path().join("base_linear_12d.lsma");
    let linear_space = StateFileSpace::new(&linear_state_path);
    execute_create(
        0,
        linear_space.clone(),
        CreateArgs {
            input_raster: Some(epoch_tifs[0].clone()),
            input_lidar: None,
            poly_order: 2,
            kin_order: 1,
            translation: false,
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
        ArrayProcessingTracker::new(total_cells as usize),
    )
    .unwrap();

    // execute_update
    group.bench_function("2_execute_update_linear_12d_prod", |b| {
        b.iter_with_setup(
            || {
                // +1 day forward
                let prev_ts = {
                    let db = MemoryMappedStateArray::open_existing(&linear_state_path).unwrap();
                    db.header.last_survey_timestamp
                };
                let current_ts = prev_ts + 86400;
                let current_dt = chrono::DateTime::from_timestamp(current_ts, 0)
                    .unwrap()
                    .naive_utc();
                let step_idx = ((current_ts - t0_dt.and_utc().timestamp()) / 86400).max(1) as usize;
                let active_tif = epoch_tifs[step_idx % epoch_tifs.len()].clone();


                let args = UpdateArgs {
                    source: UpdateSourceGroup::from_raster(active_tif),
                    insar_coherence: None,
                    insar_coherence_floor: 0.3,
                    insar_datum_offset: 0.0,
                    insar_heading_deg: None,
                    insar_incidence_deg: None,
                    insar_ref_time: None,
                    insar_unmodeled_horiz_err: 0.0,
                    survey_time: current_dt,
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
                    adaptive_c1: None,//Some(3.0),
                    wls_anchored: false,
                    fim_reset: false,
                    sensor_err_x: 0.05,
                    sensor_err_y: 0.05,
                    sensor_err_z: 0.10,
                    correlation_length: 0.0,
                };
                let tracker = ArrayProcessingTracker::new(total_cells as usize);
                (linear_space.clone(), args, tracker)
            },

            |(space, args, tracker)| {
                execute_update(0, space, None, args, prod_policy, nl_policy, tracker)
                    .expect("execute_update linear failed");
            },
        );
    });

    // Seed a non-linear DB once for IEKF benchmark
    let nl_state_path = dir.path().join("base_nonlinear_14d.lsma");
    let nl_space = StateFileSpace::new(&nl_state_path);
    execute_create(
        0,
        nl_space.clone(),
        CreateArgs {
            input_raster: Some(epoch_tifs[0].clone()),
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
        ArrayProcessingTracker::new(total_cells as usize),
    )
    .unwrap();

    // execute_update
    group.bench_function("3_execute_update_iekf_14d_prod", |b| {
        b.iter_with_setup(
            || {
                // +1 day forward
                let prev_ts = {
                    let db = MemoryMappedStateArray::open_existing(&nl_state_path).unwrap();
                    db.header.last_survey_timestamp
                };
                let current_ts = prev_ts + 86400;
                let current_dt = chrono::DateTime::from_timestamp(current_ts, 0)
                    .unwrap()
                    .naive_utc();
                let step_idx = ((current_ts - t0_dt.and_utc().timestamp()) / 86400).max(1) as usize;
                let active_tif = epoch_tifs[step_idx % epoch_tifs.len()].clone();

                let args = UpdateArgs {
                    source: UpdateSourceGroup::from_raster(active_tif),
                    insar_coherence: None,
                    insar_coherence_floor: 0.3,
                    insar_datum_offset: 0.0,
                    insar_heading_deg: None,
                    insar_incidence_deg: None,
                    insar_ref_time: None,
                    insar_unmodeled_horiz_err: 0.0,
                    survey_time: current_dt,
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
                    adaptive_c1: None,//Some(3.0),
                    wls_anchored: false,
                    fim_reset: false,
                    sensor_err_x: 0.05,
                    sensor_err_y: 0.05,
                    sensor_err_z: 0.10,
                    correlation_length: 0.0,
                };
                let tracker = ArrayProcessingTracker::new(total_cells as usize);
                (nl_space.clone(), args, tracker)
            },

            |(space, args, tracker)| {
                execute_update(0, space, None, args, prod_policy, nl_policy, tracker)
                    .expect("execute_update IEKF failed");
            },
        );
    });

    // execute_analysis (10 Layers, prob=True)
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

    group.bench_function("4_execute_analysis_10_layers_weighted", |b| {
        b.iter(|| {
            execute_analysis(
                0, nl_space.clone(), analysis_requests.clone()
            )
            .expect("execute_analysis failed");
            black_box(());
        });
    });

    let zarr_path = dir.path().join("archive_1024.zarr");
    execute_export(0, nl_space.clone(), zarr_path.clone()).expect("Seed Zarr export failed");

    let raw_bytes = std::fs::metadata(&nl_state_path).unwrap().len()
        + std::fs::metadata(nl_state_path.with_extension("ltma")).unwrap().len();
    fn dir_size(p: &std::path::Path) -> u64 {
        std::fs::read_dir(p)
            .map(|entries| {
                entries
                    .flatten()
                    .map(|e| {
                        let path = e.path();
                        if path.is_dir() { dir_size(&path) } else { e.metadata().map(|m| m.len()).unwrap_or(0) }
                    })
                    .sum()
            })
            .unwrap_or(0)
    }
    let zarr_bytes = dir_size(&zarr_path);
    println!(
        "Archival Size (1024x1024 14D): Raw = {:.2} MiB, Zarr = {:.2} MiB (Ratio: {:.2}x)",
        raw_bytes as f64 / (1024.0 * 1024.0),
        zarr_bytes as f64 / (1024.0 * 1024.0),
        raw_bytes as f64 / zarr_bytes.max(1) as f64
    );

    group.bench_function("5_execute_export_zarr_1024x1024", |b| {
        b.iter_with_setup(
            || {
                let out_zarr = dir.path().join("bench_export.zarr");
                let _ = std::fs::remove_dir_all(&out_zarr);
                out_zarr
            },

            |out_zarr| {
                execute_export(0, nl_space.clone(), out_zarr).expect("execute_export Zarr failed");
            },
        );
    });

    group.bench_function("6_execute_import_zarr_1024x1024", |b| {
        b.iter_with_setup(
            || {
                let reimp_path = dir.path().join("reimported_1024.lsma");
                let _ = std::fs::remove_file(&reimp_path);
                let _ = std::fs::remove_file(reimp_path.with_extension("ltma"));
                StateFileSpace::new(&reimp_path)
            },

            |target_space| {
                execute_import(0, target_space, zarr_path.clone()).expect("execute_import Zarr failed");
            },
        );
    });

    group.finish();
}

fn build_synthetic_geotiff(path: &std::path::Path, dim: usize, time_offset: f64) {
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

fn bench_update_domain_scaling(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let t0_dt = NaiveDateTime::parse_from_str("2025-01-01T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();

    let prod_policy = EstimationPolicy {
        robust: true,
        k0: 2.5,
        adaptive: true,
        c0: 1.0,
        c1: None,
        init_p_diag: 10.0,
        wls_anchored:false,
        fim_reset:false,
    };
    let nl_policy = NonLinearPolicy {
        max_iterations: 5,
        epsilon: 1e-4,
        lm_lambda: 1e-5,
    };

    let mut group = c.benchmark_group("Macro_Update_Domain_Scaling_IEKF14D");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(12));

    for &dim in &[512usize, 1024, 2048, 4096] {
        let total_cells = (dim * dim) as u64;
        let tif_t0 = dir.path().join(format!("dom_t0_{}.tif", dim));
        let tif_t1 = dir.path().join(format!("dom_t1_{}.tif", dim));
        build_synthetic_geotiff(&tif_t0, dim, 0.0);
        build_synthetic_geotiff(&tif_t1, dim, 0.25);

        let state_path = dir.path().join(format!("dom_nl_{}.lsma", dim));
        let space = StateFileSpace::new(&state_path);
        execute_create(
            0,
            space.clone(),
            CreateArgs {
                input_raster: Some(tif_t0.clone()),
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
            ArrayProcessingTracker::new(total_cells as usize),
        )
        .unwrap();

        group.throughput(Throughput::Elements(total_cells));
        group.bench_with_input(criterion::BenchmarkId::new("grid_dim", dim), &dim, |b, _| {
            b.iter_with_setup(
                || {
                    let prev_ts = MemoryMappedStateArray::open_existing(&state_path)
                        .unwrap()
                        .header
                        .last_survey_timestamp;
                    let current_dt = chrono::DateTime::from_timestamp(prev_ts + 86400, 0)
                        .unwrap()
                        .naive_utc();
                    let args = UpdateArgs {
                        source: UpdateSourceGroup::from_raster(tif_t1.clone()),
                        insar_coherence: None,
                        insar_coherence_floor: 0.3,
                        insar_datum_offset: 0.0,
                        insar_heading_deg: None,
                        insar_incidence_deg: None,
                        insar_ref_time: None,
                        insar_unmodeled_horiz_err: 0.0,
                        survey_time: current_dt,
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
                    };
                    (space.clone(), args, ArrayProcessingTracker::new(total_cells as usize))
                },

                |(sp, args, tracker)| {
                    execute_update(0, sp, None, args, prod_policy, nl_policy, tracker)
                        .expect("execute_update domain scaling failed");
                },
            );
        });

        let _ = std::fs::remove_file(&state_path);
        let _ = std::fs::remove_file(state_path.with_extension("ltma"));
        let _ = std::fs::remove_file(&tif_t0);
        let _ = std::fs::remove_file(&tif_t1);
    }

    group.finish();
}

criterion_group!(benches, bench_macro_cli_workflows, bench_update_domain_scaling);
criterion_main!(benches);
