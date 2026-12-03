use std::path::{Path, PathBuf};
use std::sync::Arc;
use las::{Reader,Header};
use kiddo::{ImmutableKdTree, SquaredEuclidean};

use super::DataStorageError;
use lightweight_statemodel::observation_models::{ApertureMode, DualApertureWindow};

/// # Raw LiDAR Laser Return Coordinate Primitive
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidarReturnPoint {
    pub x_dist: f64,
    pub y_dist: f64,
    pub z_elevation: f64,
}

fn extract_epsg_code_lidar(header: &Header) -> Option<u32> {
    if let Some(geotiff_crs) = header.get_geotiff_crs().ok().flatten() {
        // Prioritize the projected CRS code (e.g. UTM, State Plane)
        if let Some(proj_epsg) = geotiff_crs.get_projected_crs_geo_key_value() {
            if (1024..=32766).contains(&proj_epsg) {
                return Some(proj_epsg as u32);
            }
        }

        // Fall back to the Geodetic CRS code (e.g. WGS84, NAD83 geographic)
        if let Some(geo_epsg) = geotiff_crs.get_geodetic_crs_geo_key_value() {
            if (1024..=32766).contains(&geo_epsg) {
                return Some(geo_epsg as u32);
            }
        }
    }

    // Fallback for LAS 1.4 OGC WKT VLR/EVLR
    let wkt_records = header.vlrs().iter().chain(header.evlrs().iter());
    for vlr in wkt_records {
        if vlr.user_id.eq_ignore_ascii_case("LASF_Projection") && vlr.record_id == 2112 {
            let wkt_str = String::from_utf8_lossy(&vlr.data);
            if let Some((_, tail)) = wkt_str.rsplit_once("AUTHORITY[\"EPSG\",\"") {
                if let Some((code_str, _)) = tail.split_once('"') {
                    if let Ok(code) = code_str.parse::<u32>() {
                        if (1024..=32766).contains(&code) {
                            return Some(code);
                        }
                    }
                }
            }
        }
    }

    None
}

/// # Shared LiDAR Point Cloud Spatial Data
/// 
/// Manages point-cloud datasets from disk
/// Leverages an immutable 2D KD-Tree to handle fast queries across worker pools.
pub struct SharedLidarData {
    /// Persistent source file path tracking register
    pub path: PathBuf,
    /// Thread-safe pointer to kiddo v6's highly optimized immutable 2D spatial lookup index tree
    pub spatial_index: Arc<ImmutableKdTree<f64, 2>>,
    /// Thread-safe pointer to the contiguous data vector containing true physical measurements
    pub point_buffer: Arc<Vec<LidarReturnPoint>>,
    /// Structural background masked value assigned to anomalous or invalid elements
    pub nodata_value: f64,
    /// Absolute total count of points recorded inside the file source
    pub total_points: usize,
    pub left_anchor: f64,
    pub top_anchor: f64,
    pub epsg_code: u32,
}

impl SharedLidarData {
    /// Streams a raw `.las` or compressed `.laz` file straight from disk, extracts 
    /// the coordinates, and compiles a static KD-Tree acceleration spatial index.
    pub fn open_las<P: AsRef<Path>>(path: P) -> Result<Self, DataStorageError> {
        let path_buf = path.as_ref().to_path_buf();
        
        // Open the point cloud file stream
        let mut reader = Reader::from_path(&path_buf)
            .map_err(|e| DataStorageError::ParserError(format!("Failed to initialize LAS reader context: {:?}", e)))?;

        let total_points = reader.header().number_of_points() as usize;
        let bounds = reader.header().bounds();

        // Allocate memory buffers upfront to prevent reallocations
        let mut points = Vec::with_capacity(total_points);
        let mut coords = Vec::with_capacity(total_points);

        let point_data = reader.read_all()
            .map_err(|e| DataStorageError::ParserError(format!("Failed to read LAS point data payload: {:?}", e)))?;

        let epsg_code = extract_epsg_code_lidar(reader.header())
            .ok_or_else(|| DataStorageError::MissingCrsMetadata(path_buf.display().to_string()))?;

        if super::vincenty::EllipsoidParams::is_geographic_crs(epsg_code) {
            return Err(DataStorageError::ParserError(format!(
                "LiDAR dataset '{}' uses an unprojected geographic CRS (EPSG:{}). Reproject point cloud to a planar metric CRS before ingest.",
                path_buf.display(),
                epsg_code
            )));
        }

        // Iterate through the wrapped points from the PointData iterator
        for wrapped_point in point_data.points() {
            let point = wrapped_point
                .map_err(|e| DataStorageError::ParserError(format!("Point parsing error: {:?}", e)))?;
            
            points.push(LidarReturnPoint {
                x_dist: point.x,
                y_dist: point.y,
                z_elevation: point.z,
            });
            coords.push([point.x, point.y]);
        }

        // Compile the static 2D tree index structure out of the collected coordinate arrays
        let tree = ImmutableKdTree::new_from_slice(&coords)
            .unwrap_or_else(|_| panic!("Fatal: Failed to compile static LiDAR KD-Tree spatial index layout!"));

        Ok(Self {
            path: path_buf,
            spatial_index: Arc::new(tree),
            point_buffer: Arc::new(points),
            nodata_value: -32768.0,
            total_points,
            left_anchor: bounds.min.x,
            top_anchor: bounds.max.y,
            epsg_code
        })
    }

    /// Traverses the static KD-Tree structures via a zero-allocation stack iterator
    /// and packs neighboring points straight into a reusable `DualApertureWindow`.
    #[inline]
    pub fn harvest_observation_window(
        &self,
        center_x: f64,
        center_y: f64,
        inner_radius: f64,
        outer_radius: f64,
        aperture_mode: ApertureMode,
        window: &mut DualApertureWindow,
    ) {
        let squared_inner_radius = inner_radius * inner_radius;

        window.core_indices.clear();
        window.inner_radius = inner_radius;

        let target_search_radius = match aperture_mode {
            ApertureMode::Inner => inner_radius,
            ApertureMode::Outer => outer_radius,
        };
        let squared_target_radius = target_search_radius * target_search_radius;

        let query_point = [center_x, center_y];
        let query_iter = self.spatial_index
            .query(&query_point)
            .within::<SquaredEuclidean<f64>>(squared_target_radius)
            .unsorted()
            .iter();

        let mut count = 0usize;

        for query_item in query_iter {
            if count >= window.measurements.len() {
                let new_cap = (count * 2).max(32);
                window.measurements.resize_vertically_mut(new_cap, 0.0);
                window.grad_x.resize_vertically_mut(new_cap, 0.0);
                window.grad_y.resize_vertically_mut(new_cap, 0.0);
                window.coord_x.resize_vertically_mut(new_cap, 0.0);
                window.coord_y.resize_vertically_mut(new_cap, 0.0);
                window.valid_mask.resize_vertically_mut(new_cap, false);
            }

            let point = self.point_buffer[query_item.item as usize];
            let dx = point.x_dist - center_x;
            let dy = point.y_dist - center_y;
            let distance_squared = (dx * dx) + (dy * dy);

            if distance_squared <= squared_inner_radius {
                window.core_indices.push(count);
            }

            window.coord_x[count] = dx;
            window.coord_y[count] = dy;

            let z_val = point.z_elevation;
            if (z_val - self.nodata_value).abs() < 1e-5 || z_val.is_nan() {
                window.valid_mask[count] = false;
            } else {
                window.measurements[count] = z_val;
                window.valid_mask[count] = true;
            }

            count += 1;
        }

        // Adjust logical vector lengths in-place
        window.measurements.resize_vertically_mut(count, 0.0);
        window.grad_x.resize_vertically_mut(count, 0.0);
        window.grad_y.resize_vertically_mut(count, 0.0);
        window.coord_x.resize_vertically_mut(count, 0.0);
        window.coord_y.resize_vertically_mut(count, 0.0);
        window.valid_mask.resize_vertically_mut(count, false);

        Self::compute_point_local_gradients(window, count);
        window.finalize_and_sanitize();
    }
    
    /// Computes local `(gx, gy)` terrain gradients per point via symmetric 4-nearest-neighbor stack OLS.
    #[inline]
    fn compute_point_local_gradients(window: &mut DualApertureWindow, count: usize) {
        const MAX_STACK_PTS: usize = 128;

        let cx = window.coord_x.as_slice();
        let cy = window.coord_y.as_slice();
        let meas = window.measurements.as_slice();
        let mask = window.valid_mask.as_slice();
        let gx_out = window.grad_x.as_mut_slice();
        let gy_out = window.grad_y.as_mut_slice();

        if count <= MAX_STACK_PTS {
            let mut d_sq = [[f64::MAX; 4]; MAX_STACK_PTS];
            let mut n_dx = [[0.0f64; 4]; MAX_STACK_PTS];
            let mut n_dy = [[0.0f64; 4]; MAX_STACK_PTS];
            let mut n_dz = [[0.0f64; 4]; MAX_STACK_PTS];
            let mut n_cnt = [0u8; MAX_STACK_PTS];

            #[inline(always)]
            fn insert_neighbor(
                dist: f64,
                dx: f64,
                dy: f64,
                dz: f64,
                d: &mut [f64; 4],
                x: &mut [f64; 4],
                y: &mut [f64; 4],
                z: &mut [f64; 4],
                cnt: &mut u8,
            ) {
                if *cnt < 4 {
                    *cnt += 1;
                }
                if dist < d[0] {
                    d[3] = d[2]; x[3] = x[2]; y[3] = y[2]; z[3] = z[2];
                    d[2] = d[1]; x[2] = x[1]; y[2] = y[1]; z[2] = z[1];
                    d[1] = d[0]; x[1] = x[0]; y[1] = y[0]; z[1] = z[0];
                    d[0] = dist; x[0] = dx; y[0] = dy; z[0] = dz;
                } else if dist < d[1] {
                    d[3] = d[2]; x[3] = x[2]; y[3] = y[2]; z[3] = z[2];
                    d[2] = d[1]; x[2] = x[1]; y[2] = y[1]; z[2] = z[1];
                    d[1] = dist; x[1] = dx; y[1] = dy; z[1] = dz;
                } else if dist < d[2] {
                    d[3] = d[2]; x[3] = x[2]; y[3] = y[2]; z[3] = z[2];
                    d[2] = dist; x[2] = dx; y[2] = dy; z[2] = dz;
                } else {
                    d[3] = dist; x[3] = dx; y[3] = dy; z[3] = dz;
                }
            }

            // Symmetric upper-triangle scan: computes each pairwise distance once
            for i in 0..count {
                if !mask[i] {
                    continue;
                }
                let xi = cx[i];
                let yi = cy[i];
                let zi = meas[i];

                for j in (i + 1)..count {
                    if !mask[j] {
                        continue;
                    }
                    let dx = cx[j] - xi;
                    let dy = cy[j] - yi;
                    let dist = dx * dx + dy * dy;
                    let dz = meas[j] - zi;

                    if dist < d_sq[i][3] {
                        insert_neighbor(
                            dist, dx, dy, dz,
                            &mut d_sq[i], &mut n_dx[i], &mut n_dy[i], &mut n_dz[i], &mut n_cnt[i],
                        );
                    }
                    if dist < d_sq[j][3] {
                        insert_neighbor(
                            dist, -dx, -dy, -dz,
                            &mut d_sq[j], &mut n_dx[j], &mut n_dy[j], &mut n_dz[j], &mut n_cnt[j],
                        );
                    }
                }
            }

            for i in 0..count {
                let k = n_cnt[i] as usize;
                if !mask[i] || k < 3 {
                    gx_out[i] = 0.0;
                    gy_out[i] = 0.0;
                    continue;
                }

                let (gx, gy) = Self::solve_local_plane_ols(&n_dx[i], &n_dy[i], &n_dz[i], k);
                gx_out[i] = gx;
                gy_out[i] = gy;
            }
            return;
        }

        // Fallback for ultra-dense windows (> 128 points)
        for i in 0..count {
            if !mask[i] {
                gx_out[i] = 0.0;
                gy_out[i] = 0.0;
                continue;
            }
            let xi = cx[i];
            let yi = cy[i];
            let zi = meas[i];

            let mut d = [f64::MAX; 4];
            let mut x = [0.0; 4];
            let mut y = [0.0; 4];
            let mut z = [0.0; 4];
            let mut k = 0usize;

            for j in 0..count {
                if i == j || !mask[j] {
                    continue;
                }
                let dx = cx[j] - xi;
                let dy = cy[j] - yi;
                let dist = dx * dx + dy * dy;
                if dist < d[3] {
                    if k < 4 { k += 1; }
                    let dz = meas[j] - zi;
                    if dist < d[0] {
                        d[3] = d[2]; x[3] = x[2]; y[3] = y[2]; z[3] = z[2];
                        d[2] = d[1]; x[2] = x[1]; y[2] = y[1]; z[2] = z[1];
                        d[1] = d[0]; x[1] = x[0]; y[1] = y[0]; z[1] = z[0];
                        d[0] = dist; x[0] = dx; y[0] = dy; z[0] = dz;
                    } else if dist < d[1] {
                        d[3] = d[2]; x[3] = x[2]; y[3] = y[2]; z[3] = z[2];
                        d[2] = d[1]; x[2] = x[1]; y[2] = y[1]; z[2] = z[1];
                        d[1] = dist; x[1] = dx; y[1] = dy; z[1] = dz;
                    } else if dist < d[2] {
                        d[3] = d[2]; x[3] = x[2]; y[3] = y[2]; z[3] = z[2];
                        d[2] = dist; x[2] = dx; y[2] = dy; z[2] = dz;
                    } else {
                        d[3] = dist; x[3] = dx; y[3] = dy; z[3] = dz;
                    }
                }
            }

            if k < 3 {
                gx_out[i] = 0.0;
                gy_out[i] = 0.0;
            } else {
                let (gx, gy) = Self::solve_local_plane_ols(&x, &y, &z, k);
                gx_out[i] = gx;
                gy_out[i] = gy;
            }
        }
    }

    /// Solves the 2x2 planar OLS normal equations for 3 or 4 neighbors.
    #[inline(always)]
    fn solve_local_plane_ols(x: &[f64; 4], y: &[f64; 4], z: &[f64; 4], k: usize) -> (f64, f64) {
        let mut s_xx = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let mut s_yy = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
        let mut s_xy = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let mut s_xz = x[0] * z[0] + x[1] * z[1] + x[2] * z[2];
        let mut s_yz = y[0] * z[0] + y[1] * z[1] + y[2] * z[2];

        if k == 4 {
            s_xx += x[3] * x[3];
            s_yy += y[3] * y[3];
            s_xy += x[3] * y[3];
            s_xz += x[3] * z[3];
            s_yz += y[3] * z[3];
        }

        let det = (s_xx * s_yy) - (s_xy * s_xy);
        let trace = s_xx + s_yy;
        if det.abs() <= 1e-12 * (trace * trace) {
            (0.0, 0.0)
        } else {
            let inv_det = 1.0 / det;
            (
                ((s_xz * s_yy) - (s_yz * s_xy)) * inv_det,
                ((s_yz * s_xx) - (s_xz * s_xy)) * inv_det,
            )
        }
    }

    #[inline]
    pub fn has_valid_origin(&self, center_x: f64, center_y: f64, inner_radius: f64) -> bool {
        let squared_inner = inner_radius * inner_radius;

        self.spatial_index
            .query(&[center_x, center_y])
            .within::<SquaredEuclidean<f64>>(squared_inner)
            .unsorted()
            .iter()
            .any(|item| {
                let z_val = self.point_buffer[item.item as usize].z_elevation;
                !z_val.is_nan() && (z_val - self.nodata_value).abs() >= 1e-5
            })
    }
}

#[cfg(any(test, debug_assertions, feature = "test-utils"))]
impl SharedLidarData {
    pub fn create_pure_ram_testing_harness(points: Vec<LidarReturnPoint>, nodata_value: f64) -> Self {
        let mut coords = Vec::with_capacity(points.len());
        for p in &points {
            coords.push([p.x_dist, p.y_dist]);
        }

        let tree = ImmutableKdTree::new_from_slice(&coords)
            .unwrap_or_else(|_| panic!("Fatal: Failed to compile test LiDAR KD-Tree spatial index layout!"));

        Self {
            path: std::path::PathBuf::from("mock_ram_test.las"),
            spatial_index: Arc::new(tree),
            point_buffer: Arc::new(points),
            nodata_value,
            total_points: coords.len(),
            left_anchor: 0.0,
            top_anchor: 0.0,
            epsg_code: 32612
        }
    }
}
