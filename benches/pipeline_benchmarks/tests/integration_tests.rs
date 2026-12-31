use std::path::Path;
use chrono::NaiveDateTime;
use geotiff_writer::GeoTiffBuilder;
use ndarray::Array2;

use app_commands::{
    execute_analysis, execute_create, execute_export, execute_import, execute_update,
    CliTimeScale, CreateArgs, UpdateArgs, UpdateSourceGroup
};
use geomorphic_analysis::{ExportRasterRequest, GeomorphicParameter, ReferenceFrame};
use lightweight_statemodel::policies::{EstimationPolicy, NonLinearPolicy};
use state_array::array_ops::tracker::ArrayProcessingTracker;
use state_array::StateFileSpace;

fn write_synthetic_dem(path: &Path, dim: usize, offset: f32) {
    let mut data = Array2::<f32>::zeros((dim, dim));
    for r in 0..dim {
        for c in 0..dim {
            data[[r, c]] = 100.0 + offset + 0.2 * (c as f32) - 0.1 * (r as f32);
        }
    }
    GeoTiffBuilder::new(dim as u32, dim as u32)
        .epsg(32610)
        .origin(0.0, 0.0)
        .pixel_scale(1.0, 1.0)
        .nodata("-32768")
        .write_2d(path, data.view())
        .expect("Failed to write synthetic DEM");
}

#[test]
fn test_end_to_end_cli_workflow() {
    let dim = 16usize;
    let total_cells = dim * dim;
    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("smoke_artifacts");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).expect("Failed to create test output directory");

    let dem_t0 = out_dir.join("dem_t0.tif");
    let dem_t1 = out_dir.join("dem_t1.tif");
    write_synthetic_dem(&dem_t0, dim, 0.0);
    write_synthetic_dem(&dem_t1, dim, 0.5);

    let t0 = NaiveDateTime::parse_from_str("2025-01-01T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();
    let t1 = NaiveDateTime::parse_from_str("2025-01-02T00:00:00", "%Y-%m-%dT%H:%M:%S").unwrap();

    // Create
    let state_path = out_dir.join("site.lsma");
    let space = StateFileSpace::new(&state_path);
    execute_create(
        2,
        space.clone(),
        CreateArgs {
            input_raster: Some(dem_t0),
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
            survey_time: t0,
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
    .expect("execute_create failed");

    assert!(state_path.exists(), "State file (.lsma) was not created");
    assert!(state_path.with_extension("ltma").exists(), "Telemetry file (.ltma) was not created");

    // Update (14D IEKF)
    execute_update(
        2,
        space.clone(),
        None,
        UpdateArgs {
            source: UpdateSourceGroup::from_raster(dem_t1),
            insar_coherence: None,
            insar_coherence_floor: 0.3,
            insar_datum_offset: 0.0,
            insar_heading_deg: None,
            insar_incidence_deg: None,
            insar_ref_time: None,
            insar_unmodeled_horiz_err: 0.0,
            survey_time: t1,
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
        EstimationPolicy::default(),
        NonLinearPolicy::default(),
        ArrayProcessingTracker::new(total_cells),
    )
    .expect("execute_update failed");

    // Analyze
    let requests = vec![
        ExportRasterRequest::new(GeomorphicParameter::SlopeDeg, ReferenceFrame::Eulerian, false),
        ExportRasterRequest::new(GeomorphicParameter::PlanarVelocity, ReferenceFrame::Eulerian, true),
    ];
    execute_analysis(2, space.clone(), requests).expect("execute_analysis failed");

    let tif_outputs: Vec<_> = std::fs::read_dir(&out_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tif"))
        .collect();
    assert!(tif_outputs.len() >= 4, "Expected input + analyzed GeoTIFF files on disk");

    // Export & Re-import (Zarr round-trip)
    let zarr_path = out_dir.join("archive.zarr");
    execute_export(2, space, zarr_path.clone()).expect("execute_export failed");
    assert!(zarr_path.exists(), "Zarr archive directory was not created");

    let restored_path = out_dir.join("restored.lsma");
    let restored_space = StateFileSpace::new(&restored_path);
    execute_import(2, restored_space, zarr_path).expect("execute_import failed");
    assert!(restored_path.exists(), "Restored .lsma file was not created");

    // Clean up temporary artifacts so the repository stays clean after `cargo test`
    let _ = std::fs::remove_dir_all(&out_dir);
}
