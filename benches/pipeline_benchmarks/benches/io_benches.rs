use std::hint::black_box;
use criterion::{criterion_group, criterion_main, Criterion, Throughput, BatchSize};
use nalgebra::DVector;
use std::path::PathBuf;
use std::fs::remove_file;

use lightweight_statemodel::observation_models::DualApertureWindow;
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::system_models::{KinematicSurfaceSchema, TimeScale};
use state_array::state_io::state_mmap::MemoryMappedStateArray;

/// Generates a dense file large enough (~5 GB for 2500x2500x14D) to exceed standard CPU page caching limits.
fn setup_massive_baseline_file(path: &PathBuf, grid_dim: u64, active_sample_count: usize) -> MemoryMappedStateArray {
    let schema = KinematicSurfaceSchema {
        polynomial_order: 2,
        kinematic_order: 1,
        translation: true, // 14 state dimensions (496 bytes/cell)
        time_scale: TimeScale::Days,
    };

    println!("Initializing dense physical database footprint on NVMe for hardware tracking...");
    let db = MemoryMappedStateArray::create_new(
        path, grid_dim, grid_dim, schema, 1719244800, 
        1.0, 1.0, 0.0, 0.0, 32610, 10.0
    ).expect("Failed to create physical file anchor on NVMe");

    let writer = db.concurrent_writer();
    let seed_cell = LightweightStateModel::from_schema(&schema);
    for idx in 0..active_sample_count {
        writer.write_cell_record(idx, &seed_cell, 1719244800, 1.0, 1);
    }

    db.flush_to_disk().unwrap();
    db
}

fn bench_io_architectural_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("io_storage_layer_comparison");
    group.measurement_time(std::time::Duration::from_secs(8));
    group.sample_size(40);
    group.throughput(Throughput::Elements(1));

    let test_path = PathBuf::from("massive_hardware_io_stress_test.lsma");
    if test_path.exists() {
        let _ = std::fs::remove_file(&test_path);
    }

    let grid_dim = 1200;
    let max_safe_records = 600_000 - 2;
    let state_db = setup_massive_baseline_file(&test_path, grid_dim, max_safe_records);
    let schema = state_db.header.extract_order_blueprint();

    //group.throughput(Throughput::Bytes(state_db.cell_stride_bytes as u64));

    let heap_ram_buffer: Vec<u8> = state_db.mmap.to_vec();

    group.bench_function("mmap_page_cache_sequential_unpack", |b| {
        let mut cell = LightweightStateModel::from_schema(&schema);
        let mut cursor = 0;

        b.iter(|| {
            let status = state_db.read_cell_record(cursor, &mut cell);
            cursor = (cursor + 1) % max_safe_records;
            black_box((status, &cell));
        });
    });

    group.bench_function("mmap_page_cache_early_exit_nodata", |b| {
        let mut cell = LightweightStateModel::from_schema(&schema);
        let uninit_start = max_safe_records + 10;
        let uninit_span = 600_000;
        let mut cursor = 0;

        b.iter(|| {
            let status = state_db.read_cell_record(uninit_start + cursor, &mut cell);
            cursor = (cursor + 1) % uninit_span;
            black_box(status);
        });
    });

    group.bench_function("user_heap_vec_sequential_unpack", |b| {
        let mut cell = LightweightStateModel::from_schema(&schema);
        let mut cursor = 0;
        let stride = state_db.cell_stride_bytes;
        let dim = cell.x.len();

        b.iter(|| {
            let base_offset = state_db.header.calculate_state_data_offset(cursor);
            let record_slice = &heap_ram_buffer[base_offset..base_offset + stride];

            let update_count = u32::from_le_bytes(record_slice[0..4].try_into().unwrap());
            let last_dt = f32::from_le_bytes(record_slice[4..8].try_into().unwrap()) as f64;
            let timestamp = i64::from_le_bytes(record_slice[8..16].try_into().unwrap());

            if update_count > 0 {
                let x_ptr = unsafe { record_slice.as_ptr().add(16) as *const f32 };
                for i in 0..dim {
                    cell.x[i] = unsafe { *x_ptr.add(i) } as f64;
                }

                let p_ptr = unsafe { record_slice.as_ptr().add(16 + dim * 4) as *const f32 };
                let mut idx = 0;
                for r in 0..dim {
                    for c in 0..=r {
                        let val = unsafe { *p_ptr.add(idx) } as f64;
                        cell.p[(r, c)] = val;
                        cell.p[(c, r)] = val;
                        idx += 1;
                    }
                }
            }

            cursor = (cursor + 1) % max_safe_records;
            black_box((update_count, last_dt, timestamp, &cell));
        });
    });

    group.finish();

    drop(state_db);
    drop(heap_ram_buffer);

    if test_path.exists() {
        let _ = remove_file(test_path);
    }
}

fn bench_window_density_profiles(c: &mut Criterion) {
    let mut group = c.benchmark_group("window_density_profiles");
    let size = 441; // 21x21 window

    group.throughput(Throughput::Elements(size as u64));

    let dense_mask = DVector::from_element(size, true);
    let dense_indices: Vec<usize> = (0..size).collect();
    let dense_template = DualApertureWindow::new(
        DVector::from_element(size, 100.0), DVector::zeros(size), DVector::zeros(size),
        DVector::zeros(size), DVector::zeros(size), dense_mask, dense_indices, 10.0
    ).unwrap();

    let mut sparse_mask = DVector::from_element(size, false);
    for i in 0..size {
        if i % 5 == 0 {
            sparse_mask[i] = true;
        }
    }
    let sparse_indices: Vec<usize> = (0..size).filter(|&i| i % 5 == 0).collect();
    let sparse_template = DualApertureWindow::new(
        DVector::from_element(size, 100.0), DVector::zeros(size), DVector::zeros(size),
        DVector::zeros(size), DVector::zeros(size), sparse_mask, sparse_indices, 10.0
    ).unwrap();

    let null_mask = DVector::from_element(size, false);
    let null_template = DualApertureWindow::new(
        DVector::from_element(size, 0.0), DVector::zeros(size), DVector::zeros(size),
        DVector::zeros(size), DVector::zeros(size), null_mask, vec![], 10.0
    ).unwrap();

    group.bench_function("0_percent_null_dense_sanitize", |b| {
        b.iter_batched(
            || dense_template.clone(),
            |mut w| {
                w.finalize_and_sanitize();
                black_box(w);
            },
            BatchSize::LargeInput,
        );
    });

    group.bench_function("80_percent_null_sparse_sanitize", |b| {
        b.iter_batched(
            || sparse_template.clone(),
            |mut w| {
                w.finalize_and_sanitize();
                black_box(w);
            },
            BatchSize::LargeInput,
        );
    });

    group.bench_function("100_percent_null_empty_sanitize", |b| {
        b.iter_batched(
            || null_template.clone(),
            |mut w| {
                w.finalize_and_sanitize();
                black_box(w);
            },
            BatchSize::LargeInput,
        );
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_io_architectural_layers,
    bench_window_density_profiles,    
);
criterion_main!(benches);
