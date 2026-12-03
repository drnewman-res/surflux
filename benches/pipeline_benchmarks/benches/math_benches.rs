use std::hint::black_box;
use criterion::{criterion_group, criterion_main, Criterion, BenchmarkId, BatchSize, Throughput};
use nalgebra::{DMatrix, DVector};
use lightweight_statemodel::linear_algebra::{InPlaceLUP, InPlaceGemm};

fn seed_covariance(dim: usize) -> DMatrix<f64> {
    let mut matrix = DMatrix::zeros(dim, dim);
    for i in 0..dim {
        matrix[(i, i)] = 4.0 + (i as f64 * 0.1);
        for j in 0..i {
            let val = 0.5 / (1.0 + (i as f64 - j as f64).abs());
            matrix[(i, j)] = val; matrix[(j, i)] = val;
        }
    }
    matrix
}

fn seed_rectangular(rows: usize, cols: usize) -> DMatrix<f64> {
    let mut matrix = DMatrix::zeros(rows, cols);
    for i in 0..rows {
        for j in 0..cols {
            matrix[(i, j)] = 1.0 / (1.0 + (i as f64 - j as f64).abs());
        }
    }
    matrix
}

fn bench_solve_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("solve_scale");
    group.throughput(Throughput::Elements(1));
    
    // Explicit spatial window element lookups
    for &obs_count in &[9, 12, 14, 16, 25, 49, 121, 225, 324, 529] {
        group.bench_with_input(BenchmarkId::new("na", obs_count), &obs_count, |b, &size| {
            let matrix = seed_covariance(size);
            let rhs = DVector::from_element(size, 100.0);
            b.iter(|| {
                let lu = nalgebra::LU::new(black_box(matrix.clone()));
                let x = lu.solve(black_box(&rhs));
                black_box(x);
            });
        });

        group.bench_with_input(BenchmarkId::new("custom", obs_count), &obs_count, |b, &size| {
            let matrix = seed_covariance(size);
            let orig_rhs = DVector::from_element(size, 100.0);
            let mut pivots = vec![0; size];

            b.iter_batched(
                || (matrix.clone(), orig_rhs.clone()),
                |(mut lu_scratch, mut rhs_scratch)| {
                    InPlaceLUP::factorize(black_box(&mut lu_scratch), black_box(&mut pivots), black_box(size))
                        .expect("InPlaceLUP factorization failed during scaling bench");

                    InPlaceLUP::solve_vector(black_box(&lu_scratch), black_box(&pivots), black_box(size), black_box(&mut rhs_scratch));

                    black_box(rhs_scratch);
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_gemm_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_scale");
    group.throughput(Throughput::Elements(1));

    let state_dim = 14;

    for &obs_count in &[9, 12, 14, 16, 25, 49, 121, 225, 324, 529] {
        group.bench_with_input(BenchmarkId::new("na", obs_count), &obs_count, |b, &size| {
            let hp = seed_rectangular(size, state_dim);
            let ht = seed_rectangular(state_dim, size);
            let mut s_out = DMatrix::zeros(size, size);

            b.iter(|| {
                s_out.gemm(black_box(1.0), black_box(&hp), black_box(&ht), black_box(0.0));
                black_box(&s_out);
            });
        });

        group.bench_with_input(BenchmarkId::new("custom", obs_count), &obs_count, |b, &size| {
            let hp = seed_rectangular(size, state_dim);
            let ht = seed_rectangular(state_dim, size);
            let mut s_out = DMatrix::zeros(size, size);

            b.iter(|| {
                InPlaceGemm::gemm(black_box(&mut s_out), black_box(1.0), black_box(&hp), black_box(&ht), black_box(0.0));
                black_box(&s_out);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_solve_scaling, bench_gemm_scaling);
criterion_main!(benches);
