use std::hint::black_box;
use criterion::{criterion_group, criterion_main, Criterion, BenchmarkId, Throughput, BatchSize};
use nalgebra::{DVector};
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::system_models::{SurfaceModelSchema, TimeScale};
use lightweight_statemodel::lightweight_filter::LightweightKalmanFilter;
use lightweight_statemodel::workspace::FilterWorkspace;
use lightweight_statemodel::policies::{EstimationPolicy, NonLinearPolicy};
use lightweight_statemodel::observation_models::{DualApertureWindow, ObservationModel, ElevationSensorModel};

fn seed_env(state_dim: usize, obs_count: usize) -> (SurfaceModelSchema, LightweightStateModel, FilterWorkspace) {
    let schema = SurfaceModelSchema {
        polynomial_order: 2, kinematic_order: 1, translation: true, time_scale: TimeScale::Days,
    };
    let mut model = LightweightStateModel::from_schema(&schema);
    model.x.fill(0.1); model.p.fill_with_identity(); model.p *= 4.0;
    let ws = FilterWorkspace::new(state_dim, obs_count);
    (schema, model, ws)
}

fn seed_spatial_window(obs_count: usize) -> DualApertureWindow {
    let side = (obs_count as f64).sqrt().round() as usize;
    let half = (side as f64 - 1.0) / 2.0;

    let mut measurements = DVector::zeros(obs_count);
    let mut coord_x = DVector::zeros(obs_count);
    let mut coord_y = DVector::zeros(obs_count);

    for idx in 0..obs_count {
        let col = (idx % side) as f64 - half;
        let row = (idx / side) as f64 - half;
        coord_x[idx] = col;
        coord_y[idx] = -row;
        // Curved quadratic surface: z = 100 + 2x - 1.5y + 0.4x^2 + 0.3y^2
        measurements[idx] = 100.0 + 2.0 * col - 1.5 * (-row) + 0.4 * col * col + 0.3 * row * row;
    }

    let core_indices: Vec<usize> = (0..obs_count).collect();
    DualApertureWindow::new(
        measurements,
        DVector::from_element(obs_count, 0.1),
        DVector::from_element(obs_count, -0.1),
        coord_x,
        coord_y,
        DVector::from_element(obs_count, true),
        core_indices,
        half.max(1.0),
    )
    .expect("Failed to initialize spatial benchmark window")
}

fn seed_populated_workspace(
    state_dim: usize,
    obs_count: usize,
    window: &DualApertureWindow,
) -> (LightweightStateModel, FilterWorkspace) {
    let (schema, mut model, mut ws) = seed_env(state_dim, obs_count);
    model.x[0] = 95.0; // Non-zero initial innovation vs 100.0 surface

    let sensor = ElevationSensorModel::new(0.05, 0.05, 0.10, 0.0);
    let mut model_ws = sensor.create_model_workspace(obs_count);

    sensor.measurement_matrix(
        &schema,
        &window.coord_x,
        &window.coord_y,
        &mut ws.obs.h,
        obs_count,
    );
    sensor.measurement_covariance(
        &window.grad_x,
        &window.grad_y,
        &window.coord_x,
        &window.coord_y,
        &window.valid_mask,
        &mut ws.obs.r,
        &mut model_ws,
        obs_count,
    );

    let h_active = ws.obs.h.view((0, 0), (obs_count, state_dim));
    let mut y_active = ws.obs.y.rows_mut(0, obs_count);
    y_active.copy_from(&window.measurements.rows(0, obs_count));
    y_active.gemv(-1.0, &h_active, &model.x, 1.0);

    (model, ws)
}

fn bench_routing_pathways(c: &mut Criterion) {
    let mut group = c.benchmark_group("filter_routing");
    group.throughput(Throughput::Elements(1));

    let state_dim = 14;

    for &obs_count in &[9, 12, 14, 16, 25, 49, 121, 225, 324, 529] {
        let window = seed_spatial_window(obs_count);

        group.bench_with_input(
            BenchmarkId::new("pathway_woodbury", obs_count),
            &obs_count,

            |b, &size| {
                let (base_model, mut ws) = seed_populated_workspace(state_dim, size, &window);

                b.iter_batched(
                    || base_model.clone(),
                    |mut model| {
                        black_box(
                            LightweightKalmanFilter::execute_woodbury_update(
                                black_box(&mut model),
                                black_box(&mut ws),
                                black_box(1e-9),
                                black_box(size),
                                black_box(0.0),
                            )
                            .expect("Woodbury update failed during benchmark"),
                        );
                    },
                    BatchSize::SmallInput,
                );
            },
        );

        group.bench_with_input(
            BenchmarkId::new("pathway_dense", obs_count),
            &obs_count,

            |b, &size| {
                let (base_model, mut ws) = seed_populated_workspace(state_dim, size, &window);

                b.iter_batched(
                    || base_model.clone(),
                    |mut model| {
                        black_box(
                            LightweightKalmanFilter::execute_joseph_update(
                                black_box(&mut model),
                                black_box(&mut ws),
                                black_box(size),
                            )
                            .expect("Dense update failed during benchmark"),
                        );
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_linear_vs_iekf_production(c: &mut Criterion) {
    let mut group = c.benchmark_group("filter_linear_vs_iekf_production");
    group.throughput(Throughput::Elements(1));
    let obs_count = 25;
    let window = seed_spatial_window(obs_count);

    let policy = EstimationPolicy {
        robust: true,
        adaptive: true,
        ..Default::default()
    };
    let sensor = lightweight_statemodel::observation_models::LidarSensorModel::new(0.0, 0.0, 0.5);
    let mut model_ws = sensor.create_model_workspace(obs_count);

    // Baseline linear KF
    let lin_schema = SurfaceModelSchema {
        polynomial_order: 2,
        kinematic_order: 1,
        translation: false,
        time_scale: TimeScale::Days,
    };
    let mut base_lin_model = LightweightStateModel::from_schema(&lin_schema);
    base_lin_model.x[0] = 95.0;
    base_lin_model.p.fill_with_identity();
    base_lin_model.p *= 4.0;
    let mut lin_ws = FilterWorkspace::new(12, obs_count);
    let mut lin_core_window = DualApertureWindow::new_preallocated(obs_count);


    group.bench_function("linear_update_12d", |b| {
        b.iter_batched(
            || base_lin_model.clone(),
            |mut lin_model| {
                black_box(
                    LightweightKalmanFilter::update(
                        black_box(&mut lin_model),
                        black_box(&lin_schema),
                        black_box(&sensor),
                        black_box(&policy),
                        black_box(&window),
                        black_box(&mut lin_core_window),
                        black_box(&mut lin_ws),
                        black_box(&mut model_ws),
                        black_box(1f64)
                    ),
                )
                .expect("Filter update failed during benchmark");
            },
            BatchSize::SmallInput,
        );
    });

    let non_schema = SurfaceModelSchema {
        polynomial_order: 2,
        kinematic_order: 1,
        translation: true,
        time_scale: TimeScale::Days,
    };
    let mut base_non_model = LightweightStateModel::from_schema(&non_schema);
    base_non_model.x[0] = 95.0;
    base_non_model.x[3] = 0.5;   // Curvature r so advection Jacobian is non-zero
    base_non_model.x[5] = 0.5;   // Curvature t
    base_non_model.x[12] = 1.5;  // Initial vx guess
    base_non_model.x[13] = -1.2; // Initial vy guess
    base_non_model.p.fill_with_identity();
    base_non_model.p *= 4.0;
    let mut non_ws = FilterWorkspace::new(14, obs_count);
    let mut core_window = DualApertureWindow::new_preallocated(obs_count);

    for &loops in &[1, 3, 5, 7] {
        // epsilon: 0.0 guarantees all iterations execute without early convergence exit
        let nl_policy = NonLinearPolicy {
            max_iterations: loops,
            epsilon: 0.0,
            lm_lambda: 1e-5,
        };
        group.bench_with_input(BenchmarkId::new("iekf_update_14d_loops", loops), &loops, |b, &_l| {
            b.iter_batched(
                || base_non_model.clone(),
                |mut non_model| {
                    black_box(
                        LightweightKalmanFilter::update_with_translation(
                            black_box(&mut non_model),
                            black_box(&non_schema),
                            black_box(&window),
                            black_box(&mut core_window),
                            black_box(&sensor),
                            black_box(&policy),
                            black_box(&nl_policy),
                            black_box(&mut non_ws),
                            black_box(&mut model_ws),
                            black_box(0.8),
                        )
                        .expect("Filter update failed during benchmark"),
                    );
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_soar_sensitivity_tax(c: &mut Criterion) {
    let mut group = c.benchmark_group("filter_soar_sensitivity");
    group.throughput(Throughput::Elements(1));
    
    let state_dim = 14;
    let obs_count = 49; // 7x7 window
    let window = seed_spatial_window(obs_count);

    let correlation_lengths = vec![0.0, 5.0, 10.0, 25.0];

    for &lc in &correlation_lengths {
        group.bench_with_input(BenchmarkId::new("dense_soar_track", format!("Lc_{}", lc)), &lc, |b, &lc_val| {
            let (_schema, _model, mut ws) = seed_env(state_dim, obs_count);
            let sensor = lightweight_statemodel::observation_models::ElevationSensorModel::new(
                0.05, 0.05, 0.10, lc_val,
            );
            let mut model_ws = sensor.create_model_workspace(obs_count);

            b.iter(|| {
                black_box(sensor.measurement_covariance(
                    black_box(&window.coord_x),
                    black_box(&window.coord_y),
                    black_box(&window.grad_x),
                    black_box(&window.grad_y),
                    black_box(&window.valid_mask),
                    black_box(&mut ws.obs.r),
                    black_box(&mut model_ws),
                    black_box(obs_count),
                ));
            });
        });

        group.bench_with_input(BenchmarkId::new("full_correlated_update_14d", format!("Lc_{}", lc)), &lc, |b, &lc_val| {
            let (schema, mut base_model, mut ws) = seed_env(state_dim, obs_count);
            let mut core_window = DualApertureWindow::new_preallocated(obs_count);
            base_model.x[0] = 95.0; // Non-zero initial innovation
            let sensor = lightweight_statemodel::observation_models::ElevationSensorModel::new(
                0.05, 0.05, 0.10, lc_val,
            );
            let mut model_ws = sensor.create_model_workspace(obs_count);
            let policy = EstimationPolicy {
                robust: false,
                adaptive: false,
                ..Default::default()
            };

            b.iter_batched(
                || base_model.clone(),
                |mut model| {
                    black_box(
                        LightweightKalmanFilter::update(
                            black_box(&mut model),
                            black_box(&schema),
                            black_box(&sensor),
                            black_box(&policy),
                            black_box(&window),
                            black_box(&mut core_window),
                            black_box(&mut ws),
                            black_box(&mut model_ws),
                            black_box(1f64)
                        )
                        .expect("Correlated update failed"),
                    );
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, bench_routing_pathways, bench_linear_vs_iekf_production, bench_soar_sensitivity_tax);
criterion_main!(benches);
