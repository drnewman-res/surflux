use std::hint::black_box;
use std::time::Duration;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use tempfile::tempdir;

use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::system_models::{KinematicSurfaceSchema, TimeScale};
use lightweight_statemodel::telemetry::TelemetryRecord;

use state_array::state_io::state_mmap::MemoryMappedStateArray;
use state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray;

use geomorphic_analysis::{
    ExportRasterRequest, GeomorphicParameter, RawGeoTiff, ReferenceFrame,
    run_posterior_geomorphometry_pipeline,
};

fn seed_active_1024_databases(
    dir: &std::path::Path,
) -> (MemoryMappedStateArray, MemoryMappedTelemetryArray, i64) {
    let grid_dim = 1024u64;
    let total_cells = (grid_dim * grid_dim) as usize;
    let schema = KinematicSurfaceSchema::new(2, 1, true, TimeScale::Days);
    let init_ts = 1719244800i64;
    let update_ts = init_ts + 86400; // dt = 1.0 day

    let db_path = dir.join("geom_bench.lsma");
    let tel_path = dir.join("geom_bench.ltma");

    let mut state_db = MemoryMappedStateArray::create_new(
        &db_path, grid_dim, grid_dim, schema, init_ts,
        1.0, 1.0, 0.0, 0.0, 32610, 4.0,
    )
    .expect("Failed to create benchmark state DB");

    let mut telemetry_db = MemoryMappedTelemetryArray::create_new(&tel_path, &state_db.header)
        .expect("Failed to create benchmark telemetry DB");

    let state_writer = state_db.concurrent_writer();
    let tel_writer = telemetry_db.concurrent_writer();

    let mut cell = LightweightStateModel::from_schema(&schema);
    cell.x[0] = 100.0;  // z
    cell.x[1] = 0.25;   // dz/dx
    cell.x[2] = -0.15;  // dz/dy
    cell.x[3] = 0.02;   // d2z/dx2
    cell.x[4] = 0.005;  // d2z/dxdy
    cell.x[5] = -0.01;  // d2z/dy2
    cell.x[6] = 0.05;   // dz/dt
    cell.x[12] = 0.12;  // vx
    cell.x[13] = -0.08; // vy
    cell.p.fill_with_identity();
    cell.p *= 0.25;

    let tel_record = TelemetryRecord {
        nis: 14.2,
        d_kl: 3.1,
        rmse: 0.08,
        alpha: 0.95,
        state_discrepancy: 1.2,
        valid_obs_count: 25,
        iekf_iterations: 3,
    };

    for idx in 0..total_cells {
        state_writer.write_cell_record(idx, &cell, update_ts, 1.0, 2);
        tel_writer.write_cell_telemetry(idx, tel_record);
    }

    state_db.update_last_survey_timestamp(update_ts);
    telemetry_db.update_last_survey_timestamp(update_ts);
    state_db.flush_to_disk().unwrap();
    telemetry_db.flush_to_disk().unwrap();

    (state_db, telemetry_db, update_ts)
}

fn select_representative_layers(
    count: usize,
    _schema: &KinematicSurfaceSchema,
) -> Vec<GeomorphicParameter> {
    // Repeat a single representative spatial derivative parameter
    // Normalized cheap vs. expensive parameter kernels.
    vec![GeomorphicParameter::SlopeDeg; count]
}
// fn select_representative_layers(
//     count: usize,
//     schema: &KinematicSurfaceSchema,
// ) -> Vec<GeomorphicParameter> {
//     let all_compatible: Vec<GeomorphicParameter> = GeomorphicParameter::iter()
//         .filter(|p| p.capabilities().is_compatible_with_schema(schema))
//         .collect();

//     if count >= all_compatible.len() {
//         all_compatible
//     } else {
//         let curated = [
//             GeomorphicParameter::Elevation,
//             GeomorphicParameter::SlopeDeg,
//             GeomorphicParameter::ProfileCurvature,
//             GeomorphicParameter::GaussianCurvature,
//             GeomorphicParameter::SpatioTemporalLaplacian,
//             GeomorphicParameter::VolumetricDisplacement,
//             GeomorphicParameter::TotalChangeProbability,
//             GeomorphicParameter::ShapeChangeProbability,
//             GeomorphicParameter::PlanarVelocity,
//             GeomorphicParameter::RingCurvature,
//             GeomorphicParameter::Nis,
//             GeomorphicParameter::Rmse,
//         ];
//         curated.iter().cycle().take(count).copied().collect()
//     }
// }

fn bench_posterior_geomorphometry(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let (state_db, telemetry_db, survey_ts) = seed_active_1024_databases(dir.path());

    let schema = state_db.header.extract_order_blueprint();
    let width = state_db.header.grid_width as usize;
    let height = state_db.header.grid_height as usize;
    let total_cells = width * height;

    let mut group = c.benchmark_group("Posterior_Geomorphometry_1024x1024");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(12));

    for &layer_count in &[1usize, 5, 10, 15, 20, 25, 30, 40, 50, 75] {
        let layers = select_representative_layers(layer_count, &schema);

        // Reports throughput in total evaluations per second
        group.throughput(Throughput::Elements((total_cells * layer_count) as u64));

        let label = format!("layers_{}", layer_count);
        let requests: Vec<ExportRasterRequest> = layers
            .iter()
            .map(|&param| ExportRasterRequest::new(param, ReferenceFrame::Eulerian, false))
            .collect();

        group.bench_with_input(
            BenchmarkId::new("extract_and_export_tif", label),
            &layer_count,

            |b, _| {
                b.iter_with_setup(
                    || {
                        let mut tifs = Vec::with_capacity(layers.len());
                        for (i, req) in requests.iter().enumerate() {
                            let path = dir.path().join(format!("out_{}_{}.tif", i, req.to_file_name_stem()));
                            tifs.push(
                                RawGeoTiff::create(
                                    path, width, height, 0.0, 0.0, 1.0, 1.0, 32610, -9999.0,
                                )
                                .unwrap(),
                            );
                        }
                        tifs
                    },

                    |output_tifs| {
                        run_posterior_geomorphometry_pipeline(
                            black_box(&state_db),
                            black_box(&telemetry_db),
                            output_tifs,
                            requests.clone(),
                            survey_ts,
                        )
                        .expect("Geomorphometry pipeline failed during benchmark");
                    },
                );
            },
        );
    }

    group.finish();
}

fn bench_geomorphometry_domain_scaling(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let schema = KinematicSurfaceSchema::new(2, 1, true, TimeScale::Days);
    let init_ts = 1719244800i64;
    let update_ts = init_ts + 86400;

    let layers_10 = select_representative_layers(10, &schema);
    let requests_10: Vec<ExportRasterRequest> = layers_10
        .iter()
        .map(|&param| ExportRasterRequest::new(param, ReferenceFrame::Eulerian, false))
        .collect();

    let mut cell = LightweightStateModel::from_schema(&schema);
    cell.x.fill(0.05);
    cell.p.fill_with_identity();
    cell.p *= 0.25;

    let tel_record = TelemetryRecord {
        nis: 14.2,
        d_kl: 3.1,
        rmse: 0.08,
        alpha: 0.95,
        state_discrepancy: 1.2,
        valid_obs_count: 25,
        iekf_iterations: 3,
    };

    let mut group = c.benchmark_group("Geomorphometry_Domain_Scaling_10Layers");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(12));

    for &dim in &[512u64, 1024, 2048, 4096] {
        let total_cells = (dim * dim) as usize;
        let db_path = dir.path().join(format!("dom_{}.lsma", dim));
        let tel_path = dir.path().join(format!("dom_{}.ltma", dim));

        let mut state_db = MemoryMappedStateArray::create_new(
            &db_path, dim, dim, schema, init_ts, 1.0, 1.0, 0.0, 0.0, 32610, 4.0,
        )
        .unwrap();
        let mut telemetry_db = MemoryMappedTelemetryArray::create_new(&tel_path, &state_db.header).unwrap();

        let sw = state_db.concurrent_writer();
        let tw = telemetry_db.concurrent_writer();
        for idx in 0..total_cells {
            sw.write_cell_record(idx, &cell, update_ts, 1.0, 2);
            tw.write_cell_telemetry(idx, tel_record);
        }
        state_db.update_last_survey_timestamp(update_ts);
        telemetry_db.update_last_survey_timestamp(update_ts);
        state_db.flush_to_disk().unwrap();
        telemetry_db.flush_to_disk().unwrap();

        group.throughput(Throughput::Elements(dim * dim * 10));
        group.bench_with_input(BenchmarkId::new("grid_dim", dim), &dim, |b, _| {
            b.iter_with_setup(
                || {
                    requests_10
                        .iter()
                        .enumerate()
                        .map(|(i, req)| {
                            let p = dir.path().join(format!("out_{}_{}_{}.tif", dim, i, req.to_file_name_stem()));
                            RawGeoTiff::create(p, dim as usize, dim as usize, 0.0, 0.0, 1.0, 1.0, 32610, -9999.0).unwrap()
                        })
                        .collect::<Vec<_>>()
                },

                |output_tifs| {
                    run_posterior_geomorphometry_pipeline(
                        black_box(&state_db),
                        black_box(&telemetry_db),
                        output_tifs,
                        requests_10.clone(),
                        update_ts,
                    )
                    .unwrap();
                },
            );
        });

        drop(state_db);
        drop(telemetry_db);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(&tel_path);
    }

    group.finish();
}

criterion_group!(benches, bench_posterior_geomorphometry, bench_geomorphometry_domain_scaling);
criterion_main!(benches);
