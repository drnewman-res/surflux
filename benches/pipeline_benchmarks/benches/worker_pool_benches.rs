use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use tempfile::tempdir;

use lightweight_statemodel::system_models::{KinematicSurfaceSchema, TimeScale};
use lightweight_statemodel::observation_models::{ElevationSensorModel, LidarSensorModel};
use lightweight_statemodel::lightweight_filter::{EstimationPolicy, NonLinearPolicy};

use state_array::state_io::state_mmap::MemoryMappedStateArray;
use state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray;
use state_array::observations::raster_window::SharedRasterData;
use state_array::observations::lidar_window::{SharedLidarData, LidarReturnPoint};
use state_array::array_ops::workers::BlockParallelWorkerPool;
use state_array::array_ops::tracker::ArrayProcessingTracker;

fn bench_parallel_worker_pools(c: &mut Criterion) {
    let mut group = c.benchmark_group("End_to_End_Parallel_Worker_Pool");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(12));

    // 512 (262,144 cells, ~225 MB) to exceed CPU L3 cache
    let grid_dim = 512u64;
    let total_cells = (grid_dim * grid_dim) as usize;
    group.throughput(Throughput::Elements(total_cells as u64));

    let schema = KinematicSurfaceSchema::new(2, 1, false, TimeScale::Days);

    group.bench_function("rayon_raster_grid_512x512_12d", |b| {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("bench_grid.lsma");
        let tel_path = dir.path().join("bench_grid.ltma");

        let state_db = MemoryMappedStateArray::create_new(
            &db_path, grid_dim, grid_dim, schema, 1719244800,
            1.0, 1.0, 0.0, 0.0, 32610, 10.0,
        ).unwrap();
        state_db.flush_to_disk().unwrap();
        let state_header = state_db.header;
        drop(state_db);

        let telemetry_db = MemoryMappedTelemetryArray::create_new(
            &tel_path, &state_header,
        ).unwrap();
        drop(telemetry_db);

        let tif_path = dir.path().join("bench_terrain.tif");
        let mut base_raster = SharedRasterData::dummy_placeholder(&tif_path, grid_dim as usize, grid_dim as usize);
        base_raster.epsg_code = 32610;
        for row in 0..base_raster.rows {
            for col in 0..base_raster.columns {
                let z = 100.0 + 0.5 * (col as f64 * 0.1).sin() + 0.3 * (row as f64 * 0.1).cos();
                base_raster.matrix[[row, col]] = z;
            }
        }
        let base_matrix = base_raster.matrix.clone();

        let sensor = ElevationSensorModel::new(0.05, 0.05, 0.10, 0.0);
        let mut sim_timestamp = 1719244800i64;

        b.iter_with_setup(
            || {
                sim_timestamp += 86400;
                let s_db = MemoryMappedStateArray::open_existing(&db_path).unwrap();
                let t_db = MemoryMappedTelemetryArray::open_existing(&tel_path).unwrap();
                let raster = SharedRasterData {
                    path: tif_path.clone(),
                    matrix: base_matrix.clone(),
                    nodata_value: base_raster.nodata_value,
                    pixel_width: base_raster.pixel_width,
                    pixel_height: base_raster.pixel_height,
                    rows: base_raster.rows,
                    columns: base_raster.columns,
                    left_anchor: base_raster.left_anchor,
                    top_anchor: base_raster.top_anchor,
                    epsg_code: base_raster.epsg_code,
                    is_geographic: base_raster.is_geographic,
                    ellipsoid: base_raster.ellipsoid,
                    row_dx_meters: base_raster.row_dx_meters.clone(),
                    row_dy_meters: base_raster.row_dy_meters.clone(),
                };
                (s_db, t_db, raster, sim_timestamp)
            },

            |(s_db, t_db, raster, ts)| {
                let tracker = ArrayProcessingTracker::new(total_cells);
                BlockParallelWorkerPool::process_state_array_grid(
                    s_db, t_db, raster, sensor, EstimationPolicy::default(),
                    NonLinearPolicy::default(), 0.5, 0.5, ts, 
                    1.5, 2.5, tracker,
                ).unwrap();
                black_box(());
            },
        );
    });

    group.bench_function("rayon_lidar_cloud_512x512_12d", |b| {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("bench_lidar.lsma");
        let tel_path = dir.path().join("bench_lidar.ltma");

        let state_db = MemoryMappedStateArray::create_new(
            &db_path, grid_dim, grid_dim, schema, 1719244800,
            1.0, 1.0, 0.0, 0.0, 32610, 10.0,
        ).unwrap();
        let state_header = state_db.header;

        let mut points = Vec::with_capacity(total_cells);
        for record_idx in state_header.row_major_indices() {
            let (x, y) = state_header.index_to_coord(record_idx);
            let px = (x as f64) + 0.05;
            let py = -(y as f64) - 0.05;
            let pz = 100.0 + 0.5 * (px * 0.1).sin() + 0.3 * (py * 0.1).cos();
            points.push(LidarReturnPoint { x_dist: px, y_dist: py, z_elevation: pz });
        }
        // let offsets = [(-0.1, 0.1), (0.1, -0.1), (-0.1, -0.1), (0.1, 0.1)];
        // for record_idx in state_header.row_major_indices() {
        //     let (x, y) = state_header.index_to_coord(record_idx);
        //     let cx = x as f64;
        //     let cy = -(y as f64);
        //     for (dx, dy) in offsets {
        //         let px = cx + dx;
        //         let py = cy + dy;
        //         let pz = 100.0 + 0.5 * (px * 0.1).sin() + 0.3 * (py * 0.1).cos();
        //         points.push(LidarReturnPoint { x_dist: px, y_dist: py, z_elevation: pz });
        //     }
        // }
        state_db.flush_to_disk().unwrap();
        drop(state_db);

        let telemetry_db = MemoryMappedTelemetryArray::create_new(
            &tel_path, &state_header,
        ).unwrap();
        drop(telemetry_db);

        let base_lidar = SharedLidarData::create_pure_ram_testing_harness(points, -32768.0);
        let shared_tree = Arc::clone(&base_lidar.spatial_index);
        let shared_points = Arc::clone(&base_lidar.point_buffer);
        let total_points = base_lidar.total_points;
        let lidar_path = base_lidar.path.clone();
        let sensor = LidarSensorModel::new(0.05, 0.05, 0.10);
        let mut sim_timestamp = 1719244800i64;

        b.iter_with_setup(
            || {
                sim_timestamp += 86400;
                let s_db = MemoryMappedStateArray::open_existing(&db_path).unwrap();
                let t_db = MemoryMappedTelemetryArray::open_existing(&tel_path).unwrap();
                let lidar = SharedLidarData {
                    path: lidar_path.clone(),
                    spatial_index: Arc::clone(&shared_tree),
                    point_buffer: Arc::clone(&shared_points),
                    nodata_value: -32768.0,
                    total_points,
                    left_anchor: 0.0,
                    top_anchor: 0.0,
                    epsg_code: 32610,
                };
                (s_db, t_db, lidar, sim_timestamp)
            },

            |(s_db, t_db, lidar, ts)| {
                let tracker = ArrayProcessingTracker::new(total_cells);
                BlockParallelWorkerPool::process_state_array_lidar(
                    s_db, t_db, lidar, sensor, EstimationPolicy::default(),
                    NonLinearPolicy::default(), 0.5, 0.5, ts, 
                    1.5, 2.5, tracker, // radii match sample density of raster
                ).unwrap();
                black_box(());
            },
        );
    });

    group.finish();
}

fn bench_rayon_strong_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("Rayon_Strong_Scaling_512x512");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(12));

    let grid_dim = 512u64;
    let total_cells = (grid_dim * grid_dim) as usize;
    group.throughput(Throughput::Elements(total_cells as u64));

    let schema = KinematicSurfaceSchema::new(2, 1, false, TimeScale::Days);
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("scale_grid.lsma");
    let tel_path = dir.path().join("scale_grid.ltma");

    let state_db = MemoryMappedStateArray::create_new(
        &db_path, grid_dim, grid_dim, schema, 1719244800,
        1.0, 1.0, 0.0, 0.0, 32610, 10.0,
    ).unwrap();
    state_db.flush_to_disk().unwrap();
    let state_header = state_db.header;
    drop(state_db);

    let telemetry_db = MemoryMappedTelemetryArray::create_new(&tel_path, &state_header).unwrap();
    drop(telemetry_db);

    let tif_path = dir.path().join("scale_terrain.tif");
    let mut base_raster = SharedRasterData::dummy_placeholder(&tif_path, grid_dim as usize, grid_dim as usize);
    base_raster.epsg_code = 32610;
    for row in 0..base_raster.rows {
        for col in 0..base_raster.columns {
            base_raster.matrix[[row, col]] =
                100.0 + 0.5 * (col as f64 * 0.1).sin() + 0.3 * (row as f64 * 0.1).cos();
        }
    }
    let base_matrix = base_raster.matrix.clone();
    let sensor = ElevationSensorModel::new(0.05, 0.05, 0.10, 0.0);

    let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let mut thread_counts = vec![1, 2, 4, 8, 16, 24, 32];
    thread_counts.retain(|&t| t < max_threads);
    thread_counts.push(max_threads);

    for threads in thread_counts {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("Failed to build scoped Rayon pool");

        let mut sim_timestamp = 1719244800i64;

        group.bench_with_input(
            BenchmarkId::new("raster_threads", threads),
            &threads,

            |b, _| {
                b.iter_with_setup(
                    || {
                        sim_timestamp += 86400;
                        let s_db = MemoryMappedStateArray::open_existing(&db_path).unwrap();
                        let t_db = MemoryMappedTelemetryArray::open_existing(&tel_path).unwrap();
                        let raster = SharedRasterData {
                            path: tif_path.clone(),
                            matrix: base_matrix.clone(),
                            nodata_value: base_raster.nodata_value,
                            pixel_width: base_raster.pixel_width,
                            pixel_height: base_raster.pixel_height,
                            rows: base_raster.rows,
                            columns: base_raster.columns,
                            left_anchor: base_raster.left_anchor,
                            top_anchor: base_raster.top_anchor,
                            epsg_code: base_raster.epsg_code,
                            is_geographic: base_raster.is_geographic,
                            ellipsoid: base_raster.ellipsoid,
                            row_dx_meters: base_raster.row_dx_meters.clone(),
                            row_dy_meters: base_raster.row_dy_meters.clone(),
                        };
                        (s_db, t_db, raster, sim_timestamp)
                    },
                    |(s_db, t_db, raster, ts)| {
                    let tracker = ArrayProcessingTracker::new(total_cells);
                        pool.install(|| {
                            BlockParallelWorkerPool::process_state_array_grid(
                                s_db, t_db, raster, sensor, EstimationPolicy::default(),
                                NonLinearPolicy::default(), 0.5, 0.5, ts, 
                                1.5, 2.5, tracker,
                            )
                            .unwrap();
                        });
                        black_box(());
                    },
                );
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_parallel_worker_pools, bench_rayon_strong_scaling);
criterion_main!(benches);
