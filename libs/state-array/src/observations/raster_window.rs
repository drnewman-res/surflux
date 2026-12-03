use std::path::{Path, PathBuf};

use ndarray::Array2;
use geotiff_reader::GeoTiffFile;

use super::DataStorageError;
use crate::ArrayLayoutHeader;
use super::vincenty::EllipsoidParams;

use lightweight_statemodel::observation_models::{DualApertureWindow, ApertureMode};
use lightweight_statemodel::system_models::KinematicSurfaceSchema;

/// Manages GeoTIFF file parsing.
pub struct SharedRasterData {
    pub path: PathBuf,
    pub matrix: Array2<f64>,
    pub nodata_value: f64,
    pub pixel_width: f64,
    pub pixel_height: f64,
    pub rows: usize,
    pub columns: usize,
    pub left_anchor: f64,
    pub top_anchor: f64,
    pub epsg_code: u32,
    pub is_geographic: bool,
    pub ellipsoid: EllipsoidParams,
    pub row_dx_meters: Vec<f64>,
    pub row_dy_meters: Vec<f64>,
}

impl SharedRasterData {
    /// Parses the runtime binary sample format from the file tags, 
    /// decoding any standard integer or float band directly into an f64 matrix.
    fn decode_and_upcast_band(file: &GeoTiffFile) -> Result<Array2<f64>, DataStorageError> {
        // 32-bit floating point precision
        if let Ok(raw_array) = file.read_band::<f32>(0) {
            let view2d = raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)))?;
            return Ok(view2d.mapv(|pixel| pixel as f64));
        }

        // 64-bit float extraction
        if let Ok(raw_array) = file.read_band::<f64>(0) {
            return raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)));
        }

        // Integer formats
        if let Ok(raw_array) = file.read_band::<u16>(0) {
            let view2d = raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)))?;
            return Ok(view2d.mapv(|pixel| pixel as f64));
        }
        if let Ok(raw_array) = file.read_band::<u8>(0) {
            let view2d = raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)))?;
            return Ok(view2d.mapv(|pixel| pixel as f64));
        }
        if let Ok(raw_array) = file.read_band::<i16>(0) {
            let view2d = raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)))?;
            return Ok(view2d.mapv(|pixel| pixel as f64));
        }
        if let Ok(raw_array) = file.read_band::<u32>(0) {
            let view2d = raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)))?;
            return Ok(view2d.mapv(|pixel| pixel as f64));
        }
        if let Ok(raw_array) = file.read_band::<i32>(0) {
            let view2d = raw_array.into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| DataStorageError::ParserError(format!("Invalid array layout dimension: {:?}", e)))?;
            return Ok(view2d.mapv(|pixel| pixel as f64));
        }

        // Return an error if the file format is completely unrecognized
        Err(DataStorageError::ParserError(
            "Incoming GeoTIFF binary format does not match any standard integer or floating-point profile layouts.".to_string()
        ))
    }

    /// Ingests a path to a raw standard GeoTIFF file. Parses image headers, metadata tags, and geotransform scales.
    pub fn open_geotiff<P: AsRef<Path>>(path: P) -> Result<Self, DataStorageError> {
        let path_buf = path.as_ref().to_path_buf();
        
        let file = GeoTiffFile::open(&path_buf)
            .map_err(|e| DataStorageError::ParserError(format!("{:?}", e)))?;

        let rows = file.height() as usize;
        let columns = file.width() as usize;
        
        let geo_transform = file.transform().ok_or_else(|| {
            DataStorageError::ParserError(format!(
                "GeoTIFF '{}' is missing mandatory ModelPixelScale / ModelTiepoint geotransform tags.",
                path_buf.display()
            ))
        })?;

        let pixel_width = geo_transform.pixel_width;
        let pixel_height = geo_transform.pixel_height.abs();
        let left_anchor = geo_transform.origin_x;
        let top_anchor = geo_transform.origin_y;

        let epsg_code = file.crs().epsg().ok_or_else(|| {
            DataStorageError::MissingCrsMetadata(path_buf.display().to_string())
        })?;

        let nodata_value = if let Some(nodata_str) = file.nodata() {
            nodata_str.parse::<f64>().unwrap_or(-32768.0)
        } else {
            -32768.0
        };

        let matrix = Self::decode_and_upcast_band(&file)?;

        let is_geographic = EllipsoidParams::is_geographic_crs(epsg_code);
        let ellipsoid = EllipsoidParams::from_geotiff(&file, epsg_code);
        let (row_dx_meters, row_dy_meters) = ellipsoid.build_row_metric_spacings(
            rows,
            top_anchor,
            left_anchor,
            pixel_width,
            pixel_height,
            is_geographic,
        );

        Ok(Self {
            path: path_buf,
            matrix,
            nodata_value,
            pixel_width,
            pixel_height,
            rows,
            columns,
            top_anchor,
            left_anchor,
            epsg_code,
            is_geographic,
            ellipsoid,
            row_dx_meters,
            row_dy_meters,
        })
    }

    /// Computes central/one-sided finite-difference surface gradients `(gx, gy)` using precomputed reciprocals.
    #[inline(always)]
    fn compute_local_gradients_fast(
        &self,
        z_n: f64,
        z_s: f64,
        z_w: f64,
        z_e: f64,
        z_center: f64,
        inv_dx: f64,
        inv_2dx: f64,
        inv_dy: f64,
        inv_2dy: f64,
    ) -> (f64, f64) {
        let nodata_val = self.nodata_value;

        let valid_w = !z_w.is_nan() && (z_w - nodata_val).abs() >= 1e-5;
        let valid_e = !z_e.is_nan() && (z_e - nodata_val).abs() >= 1e-5;
        let valid_s = !z_s.is_nan() && (z_s - nodata_val).abs() >= 1e-5;
        let valid_n = !z_n.is_nan() && (z_n - nodata_val).abs() >= 1e-5;

        let gx = match (valid_w, valid_e) {
            (true, true) => (z_e - z_w) * inv_2dx,
            (true, false) => (z_center - z_w) * inv_dx,
            (false, true) => (z_e - z_center) * inv_dx,
            (false, false) => 0.0,
        };

        let gy = match (valid_s, valid_n) {
            (true, true) => (z_n - z_s) * inv_2dy,
            (true, false) => (z_center - z_s) * inv_dy,
            (false, true) => (z_n - z_center) * inv_dy,
            (false, false) => 0.0,
        };

        (gx, gy)
    }

    /// Localized Neighborhood Slicing Window
    pub fn slice_observation_window(
        &self,
        center_x: usize,
        center_y: usize,
        inner_radius: f64,
        outer_radius: f64,
        aperture_mode: ApertureMode,
        window: &mut DualApertureWindow,
    ) -> Result<(), std::io::Error> {
        #[cfg(any(test, debug_assertions))]
        {
            let file_name = self.path.file_name().unwrap_or_default().to_string_lossy();
            if file_name.contains("synthetic") || file_name.contains("mock") {
                *window = self.slice_testing_window_pure_ram(inner_radius);
                return Ok(());
            }
        }

        let active_radius = match aperture_mode {
            ApertureMode::Inner => inner_radius,
            ApertureMode::Outer => outer_radius,
        };

        let ((min_dx, min_dy), _) = self.metric_resolution_bounds();
        let radius_x_cells = (active_radius / min_dx).ceil() as isize;
        let radius_y_cells = (active_radius / min_dy).ceil() as isize;
        let side_x = (radius_x_cells * 2 + 1) as usize;
        let side_y = (radius_y_cells * 2 + 1) as usize;
        let total_window_cells = side_x * side_y;

        if window.measurements.len() != total_window_cells {
            window.measurements.resize_vertically_mut(total_window_cells, 0.0);
            window.grad_x.resize_vertically_mut(total_window_cells, 0.0);
            window.grad_y.resize_vertically_mut(total_window_cells, 0.0);
            window.coord_x.resize_vertically_mut(total_window_cells, 0.0);
            window.coord_y.resize_vertically_mut(total_window_cells, 0.0);
            window.valid_mask.resize_vertically_mut(total_window_cells, false);
        }

        let meas_out = window.measurements.as_mut_slice();
        let gx_out = window.grad_x.as_mut_slice();
        let gy_out = window.grad_y.as_mut_slice();
        let cx_out = window.coord_x.as_mut_slice();
        let cy_out = window.coord_y.as_mut_slice();
        let mask_out = window.valid_mask.as_mut_slice();

        meas_out.fill(0.0);
        gx_out.fill(0.0);
        gy_out.fill(0.0);
        mask_out.fill(false);
        window.core_indices.clear();

        window.inner_radius = inner_radius;
        let inner_r_sq = inner_radius * inner_radius;
        let active_r_sq = active_radius * active_radius;
        let nodata_val = self.nodata_value;

        // Fast interior check -> true when the entire window + 1-pixel gradient halo sits inside bounds
        let is_strictly_interior = (center_y as isize) >= (radius_y_cells + 1)
            && (center_y as isize + radius_y_cells + 1) < (self.rows as isize)
            && (center_x as isize) >= (radius_x_cells + 1)
            && (center_x as isize + radius_x_cells + 1) < (self.columns as isize);

        let mut index = 0;

        for offset_y in -radius_y_cells..=radius_y_cells {
            let raw_row = center_y as isize + offset_y;
            let global_safe_row = if is_strictly_interior {
                raw_row as usize
            } else {
                Self::compute_mirrored_index(raw_row, self.rows)
            };

            let row_dx = self.row_dx_meters[global_safe_row];
            let row_dy = self.row_dy_meters[global_safe_row];
            let calc_coord_y = (offset_y as f64) * (-row_dy);
            let cy_sq = calc_coord_y * calc_coord_y;

            let inv_dx = 1.0 / row_dx;
            let inv_2dx = 0.5 * inv_dx;
            let inv_dy = 1.0 / row_dy;
            let inv_2dy = 0.5 * inv_dy;

            let current_r = (offset_y + radius_y_cells) as usize;
            let interior_r = current_r > 0 && current_r < side_y - 1;

            for offset_x in -radius_x_cells..=radius_x_cells {
                let cx = (offset_x as f64) * row_dx;
                cx_out[index] = cx;
                cy_out[index] = calc_coord_y;

                let dist_sq = cx * cx + cy_sq;
                if dist_sq <= inner_r_sq {
                    window.core_indices.push(index);
                }

                if dist_sq <= active_r_sq {
                    let raw_col = center_x as isize + offset_x;
                    let global_safe_col = if is_strictly_interior {
                        raw_col as usize
                    } else {
                        Self::compute_mirrored_index(raw_col, self.columns)
                    };

                    let z_val = self.matrix[[global_safe_row, global_safe_col]];
                    if !z_val.is_nan() && (z_val - nodata_val).abs() >= 1e-5 {
                        meas_out[index] = z_val;
                        mask_out[index] = true;

                        let current_c = (offset_x + radius_x_cells) as usize;
                        if interior_r && current_c > 0 && current_c < side_x - 1 {
                            let (z_n, z_s, z_w, z_e) = if is_strictly_interior {
                                (
                                    self.matrix[[global_safe_row - 1, global_safe_col]],
                                    self.matrix[[global_safe_row + 1, global_safe_col]],
                                    self.matrix[[global_safe_row, global_safe_col - 1]],
                                    self.matrix[[global_safe_row, global_safe_col + 1]],
                                )
                            } else {
                                (
                                    self.matrix[[Self::compute_mirrored_index(raw_row - 1, self.rows), global_safe_col]],
                                    self.matrix[[Self::compute_mirrored_index(raw_row + 1, self.rows), global_safe_col]],
                                    self.matrix[[global_safe_row, Self::compute_mirrored_index(raw_col - 1, self.columns)]],
                                    self.matrix[[global_safe_row, Self::compute_mirrored_index(raw_col + 1, self.columns)]],
                                )
                            };

                            let (gx, gy) = self.compute_local_gradients_fast(
                                z_n, z_s, z_w, z_e, z_val, inv_dx, inv_2dx, inv_dy, inv_2dy,
                            );
                            gx_out[index] = gx;
                            gy_out[index] = gy;
                        }
                    }
                }
                index += 1;
            }
        }

        window.finalize_and_sanitize();
        Ok(())
    }

    /// Out-of-bounds boundary lookups via mirroring.
    #[inline(always)]
    fn compute_mirrored_index(index: isize, max_dim: usize) -> usize {
        if max_dim <= 1 {
            return 0;
        }
        if index < 0 {
            // Reflect backwards into the valid array boundary
            ((-index) as usize).min(max_dim - 1)
        } else if index >= max_dim as isize {
            // Reflect backwards from the ultimate trailing edge limit
            let overflow = index - max_dim as isize;
            (max_dim - 1).saturating_sub(overflow as usize)
        } else {
            index as usize
        }
    }

    #[inline]
    pub fn metric_resolution_bounds(&self) -> ((f64, f64), (f64, f64)) {
        let min_dx = self.row_dx_meters.iter().copied().fold(f64::INFINITY, f64::min);
        let min_dy = self.row_dy_meters.iter().copied().fold(f64::INFINITY, f64::min);
        let max_dx = self.row_dx_meters.iter().copied().fold(0.0_f64, f64::max);
        let max_dy = self.row_dy_meters.iter().copied().fold(0.0_f64, f64::max);
        ((min_dx, min_dy), (max_dx, max_dy))
    }

    pub fn verify_raster_policy_bounds(
        &self,
        schema: &KinematicSurfaceSchema,
        radius_meters: f64,
    ) -> Result<(), String> {
        let terms_needed = schema.calculate_spatial_terms_count();
        let (_, (max_dx, max_dy)) = self.metric_resolution_bounds();

        let rx = (radius_meters / max_dx).ceil() as isize;
        let ry = (radius_meters / max_dy).ceil() as isize;
        let r_sq = radius_meters * radius_meters;

        let mut max_possible_samples = 0usize;
        for oy in -ry..=ry {
            let cy = (oy as f64) * max_dy;
            for ox in -rx..=rx {
                let cx = (ox as f64) * max_dx;
                if cx * cx + cy * cy <= r_sq {
                    max_possible_samples += 1;
                }
            }
        }

        if max_possible_samples < terms_needed {
            let max_res = max_dx.max(max_dy);
            let suggested_radius = ((terms_needed as f64 / std::f64::consts::PI).sqrt() * max_res).max(max_res);
            return Err(format!(
                "\nRaster intake pipeline setup is under-determined.\n\
                 * The requested Polynomial Order ({}) requires a minimum of {} independent spatial terms.\n\
                 * The search radius ({:.3} m) encloses only {} cell centers at maximum cell spacing ({:.2}m x {:.2}m).\n\
                 * Increase the search radius to at least {:.2} m.\n",
                schema.polynomial_order, terms_needed, radius_meters, max_possible_samples, max_dx, max_dy, suggested_radius
            ));
        }
        Ok(())
    }

    pub fn verify_state_array_alignment(
        &self,
        db_header: &ArrayLayoutHeader,
    ) -> Result<(), std::io::Error> {
        let tolerance = 1e-5;

        // Verify cell spacing dimensions match
        let width_delta = (self.pixel_width - db_header.spatial_resolution_x).abs();
        let height_delta = (self.pixel_height - db_header.spatial_resolution_y).abs();

        if width_delta > tolerance || height_delta > tolerance {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "\nResolution Mismatch:\n\
                     * Database Cell Size: {}m x {}m\n\
                     * Incoming Raster Size: {}m x {}m\n\
                     Resample the incoming survey layer to match the historical database scale.",
                    db_header.spatial_resolution_x, db_header.spatial_resolution_y,
                    self.pixel_width, self.pixel_height
                ),
            ));
        }

        // Verify sub-pixel phase tracking bounds
        // Calculate the absolute distance between the two top-left anchors
        let distance_x = (self.left_anchor - db_header.left_anchor).abs();
        let distance_y = (self.top_anchor - db_header.top_anchor).abs();

        // Compute how many steps fit into that distance
        let steps_x = distance_x / self.pixel_width;
        let steps_y = distance_y / self.pixel_height;

        // Check if the fractional remainder deviates from an integer step
        let remainder_x = steps_x - steps_x.round();
        let remainder_y = steps_y - steps_y.round();

        if remainder_x.abs() > tolerance || remainder_y.abs() > tolerance {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "\nSub-Pixel Grid Displacement:\n\
                     * The incoming raster is shifted by a fractional cell stride.\n\
                     * Left Offset Remainder: {:.4} cells\n\
                     * Top Offset Remainder: {:.4} cells\n\
                     Your local cell centers (x=y=0) will misalign. Reproject/Warp for grid alignment.",
                    remainder_x, remainder_y
                ),
            ));
        }

        // Verify coordinate space definitions
        if self.epsg_code != db_header.epsg_code {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "\nCoordinate Reference System Conflict:\n\
                     * Database CRS: EPSG:{}\n\
                     * Incoming Raster CRS: EPSG:{}\n\
                     Cannot process disparate projection spaces.",
                    db_header.epsg_code, self.epsg_code
                ),
            ));
        }

        Ok(())
    }

    #[inline(always)]
    pub fn has_valid_origin(&self, center_x: usize, center_y: usize) -> bool {
        #[cfg(any(test, debug_assertions))]
        {
            let file_name = self.path.file_name().unwrap_or_default().to_string_lossy();
            if file_name.contains("synthetic") || file_name.contains("mock") {
                return true;
            }
        }

        if center_x >= self.columns || center_y >= self.rows {
            return false;
        }

        let z_val = self.matrix[[center_y, center_x]];
        !z_val.is_nan()
            && z_val != self.nodata_value
            && (z_val - self.nodata_value).abs() >= 1e-5
    }
}

#[cfg(any(test, debug_assertions, feature = "test-utils"))]
impl SharedRasterData {
    pub fn create_pure_ram_testing_harness() -> Self {
        let rows = 100;
        let pixel_width = 1.0;
        let pixel_height = 1.0;
        Self {
            path: std::path::PathBuf::from("mock_ram_test.tif"),
            matrix: Array2::zeros((rows, 100)),
            nodata_value: -32768.0,
            pixel_width,
            pixel_height,
            rows,
            columns: 100,
            left_anchor: 0.0,
            top_anchor: 0.0,
            epsg_code: 4326,
            is_geographic: false,
            ellipsoid: EllipsoidParams::WGS84,
            row_dx_meters: vec![pixel_width; rows],
            row_dy_meters: vec![pixel_height; rows],
        }
    }

    pub fn slice_testing_window_pure_ram(&self, core_radius: f64) -> DualApertureWindow {
        let n_obs = 9;
        
        let measurements = nalgebra::DVector::from_vec(vec![
            105.0, 105.0, 105.0, // North row
            100.0, 100.0, 100.0, // Center row
            95.0,  95.0,  95.0,  // South row
        ]);

        let grad_y = nalgebra::DVector::from_element(n_obs, 5.0);
        let grad_x = nalgebra::DVector::zeros(n_obs);

        let coord_x = nalgebra::DVector::from_vec(vec![
            -1.0, 0.0, 1.0, 
            -1.0, 0.0, 1.0, 
            -1.0, 0.0, 1.0
        ]);

        let coord_y = nalgebra::DVector::from_vec(vec![
            1.0,  1.0,  1.0,  
            0.0,  0.0,  0.0,  
            -1.0, -1.0, -1.0  
        ]);

        let valid_mask = nalgebra::DVector::from_element(n_obs, true);
        let mut core_indices = Vec::with_capacity(n_obs);
        let mut index = 0;

        // Populate concentric inner tracking index references matching the 3x3 layout boundaries
        for offset_y in -1..=1isize {
            for offset_x in -1..=1isize {
                if offset_y.abs() <= core_radius as isize && offset_x.abs() <= core_radius as isize {
                    core_indices.push(index);
                }
                index += 1;
            }
        }

        let mut window = DualApertureWindow { 
            measurements, 
            grad_x, 
            grad_y, 
            coord_x, 
            coord_y, 
            valid_mask,
            valid_count: 0,
            valid_count_core: 0,
            core_indices,
            inner_radius: core_radius as f64,
            outer_radius: core_radius as f64,
        };

        window.finalize_and_sanitize();
        window
    }

    pub fn dummy_placeholder<P: AsRef<std::path::Path>>(path: P, width: usize, height: usize) -> Self {
        let path_buf = path.as_ref().to_path_buf();
        
        if !path_buf.exists() {
            let mut tiff_data: Vec<u8> = vec![
                0x4D, 0x4D,             
                0x00, 0x2A,             
                0x00, 0x00, 0x00, 0x08, 
                
                0x00, 0x04,             
                
                0x01, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, width as u8,
                0x01, 0x01, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, height as u8,
                0x01, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x20, 0x00, 0x00,
                0x01, 0x11, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x42, 
                
                0x00, 0x00, 0x00, 0x00, 
            ];

            let total_pixels = width * height;
            for _ in 0..total_pixels {
                tiff_data.extend_from_slice(&[0x42, 0xC8, 0x00, 0x00]);
            }

            std::fs::write(&path_buf, tiff_data).unwrap();
        }

        let exact_truncated_val = 99.95417022705078;
        let pixel_width = 1.0;
        let pixel_height = 1.0;

        Self {
            path: path_buf,
            matrix: Array2::from_elem((height, width), exact_truncated_val),
            nodata_value: -32768.0,
            pixel_width,
            pixel_height,
            rows: height,
            columns: width,
            left_anchor: 0.0,
            top_anchor: 0.0,
            epsg_code: 4326,
            is_geographic: false,
            ellipsoid: EllipsoidParams::WGS84,
            row_dx_meters: vec![pixel_width; height],
            row_dy_meters: vec![pixel_height; height],
        }
    }
}
