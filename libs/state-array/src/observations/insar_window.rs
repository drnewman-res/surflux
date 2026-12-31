use std::path::Path;

use super::DataStorageError;
use super::raster_window::SharedRasterData;
use crate::ArrayLayoutHeader;

use lightweight_statemodel::observation_models::{ApertureMode, DualApertureWindow};
use lightweight_statemodel::system_models::SurfaceModelSchema;

/// # Coupled InSAR Displacement & Optional Coherence Data Container
///
/// Wraps a primary Line-of-Sight (LOS) displacement GeoTIFF (in meters)
/// and an optional co-registered coherence GeoTIFF (gamma in [0.0, 1.0]).
pub struct SharedInsarData {
    pub disp_raster: SharedRasterData,
    pub coherence_raster: Option<SharedRasterData>,
    pub coherence_floor: f64,
    /// Optional constant datum offset (in meters) subtracted from valid displacement pixels.
    pub datum_offset_m: f64,
}

impl SharedInsarData {
    /// Opens a primary LOS displacement GeoTIFF (in meters) with an optional coherence GeoTIFF.
    /// Enforces exact grid, transform, and CRS parity between the two rasters when coherence is supplied.
    pub fn open_geotiff<P: AsRef<Path>>(
        disp_path: P,
        coherence_path: Option<P>,
        coherence_floor: f64,
        datum_offset_m: f64,
    ) -> Result<Self, DataStorageError> {
        let disp_raster = SharedRasterData::open_geotiff(disp_path)?;

        let coherence_raster = match coherence_path {
            Some(coh_p) => {
                let coh = SharedRasterData::open_geotiff(coh_p)?;

                if disp_raster.rows != coh.rows || disp_raster.columns != coh.columns {
                    return Err(DataStorageError::ParserError(format!(
                        "InSAR layer dimension mismatch: Displacement is {}x{}, Coherence is {}x{}",
                        disp_raster.columns, disp_raster.rows, coh.columns, coh.rows
                    )));
                }

                let tol = 1e-5;
                if (disp_raster.pixel_width - coh.pixel_width).abs() > tol
                    || (disp_raster.pixel_height - coh.pixel_height).abs() > tol
                    || (disp_raster.left_anchor - coh.left_anchor).abs() > tol
                    || (disp_raster.top_anchor - coh.top_anchor).abs() > tol
                    || disp_raster.epsg_code != coh.epsg_code
                {
                    return Err(DataStorageError::ParserError(
                        "InSAR coherence transform or CRS does not match the displacement GeoTIFF."
                            .to_string(),
                    ));
                }

                Some(coh)
            }
            None => None,
        };

        Ok(Self {
            disp_raster,
            coherence_raster,
            coherence_floor: coherence_floor.clamp(0.0, 1.0),
            datum_offset_m,
        })
    }

    /// Validates that the state schema contains Layer 1 (`kinematic_order >= 1`) for InSAR to observe.
    pub fn verify_schema_compatibility(schema: &SurfaceModelSchema) -> Result<(), String> {
        if schema.kinematic_order == 0 {
            return Err(
                "InSAR observes vertical velocity rates (Layer 1), \
                 but the database schema has `kinematic_order == 0` (no velocity states exist)."
                    .to_string(),
            );
        }
        Ok(())
    }

    #[inline]
    pub fn verify_raster_policy_bounds(
        &self,
        schema: &SurfaceModelSchema,
        radius_meters: f64,
    ) -> Result<(), String> {
        self.disp_raster.verify_raster_policy_bounds(schema, radius_meters)
    }

    #[inline]
    pub fn verify_state_array_alignment(
        &self,
        db_header: &ArrayLayoutHeader,
    ) -> Result<(), std::io::Error> {
        self.disp_raster.verify_state_array_alignment(db_header)
    }

    #[inline]
    pub fn metric_resolution_bounds(&self) -> ((f64, f64), (f64, f64)) {
        self.disp_raster.metric_resolution_bounds()
    }

    /// Checks whether the center pixel has valid displacement and passes the coherence threshold.
    #[inline(always)]
    pub fn has_valid_origin(&self, center_x: usize, center_y: usize) -> bool {
        if !self.disp_raster.has_valid_origin(center_x, center_y) {
            return false;
        }

        if let Some(coh) = &self.coherence_raster {
            if !coh.has_valid_origin(center_x, center_y) {
                return false;
            }
            let gamma = coh.matrix[[center_y, center_x]];
            if gamma.is_nan() || gamma < self.coherence_floor {
                return false;
            }
        }

        true
    }

    /// Slices the spatial neighborhood using disp_raster, subtracts datum_offset_m,
    /// and packs per-pixel coherence gamma into window.grad_x (1.0 if no coherence raster).
    pub fn slice_observation_window(
        &self,
        center_x: usize,
        center_y: usize,
        inner_radius: f64,
        outer_radius: f64,
        aperture_mode: ApertureMode,
        window: &mut DualApertureWindow,
    ) -> Result<(), std::io::Error> {
        self.disp_raster.slice_observation_window(
            center_x,
            center_y,
            inner_radius,
            outer_radius,
            aperture_mode,
            window,
        )?;

        let total_cells = window.measurements.len();
        let meas_out = window.measurements.as_mut_slice();
        let gx_out = window.grad_x.as_mut_slice();
        let gy_out = window.grad_y.as_mut_slice();
        let mask_out = window.valid_mask.as_mut_slice();

        gy_out.fill(0.0);

        match &self.coherence_raster {
            None => {
                for i in 0..total_cells {
                    if mask_out[i] {
                        meas_out[i] -= self.datum_offset_m;
                        gx_out[i] = 1.0; // Default coherence = 1.0
                    }
                }
            }
            Some(coh) => {
                let ((min_dx, min_dy), _) = self.disp_raster.metric_resolution_bounds();
                let active_radius = match aperture_mode {
                    ApertureMode::Inner => inner_radius,
                    ApertureMode::Outer => outer_radius,
                };
                let radius_x_cells = (active_radius / min_dx).ceil() as isize;
                let radius_y_cells = (active_radius / min_dy).ceil() as isize;

                let is_strictly_interior = (center_y as isize) >= (radius_y_cells + 1)
                    && (center_y as isize + radius_y_cells + 1) < (coh.rows as isize)
                    && (center_x as isize) >= (radius_x_cells + 1)
                    && (center_x as isize + radius_x_cells + 1) < (coh.columns as isize);

                let coh_nodata = coh.nodata_value;
                let mut index = 0usize;

                for offset_y in -radius_y_cells..=radius_y_cells {
                    let raw_row = center_y as isize + offset_y;
                    let safe_row = if is_strictly_interior {
                        raw_row as usize
                    } else {
                        Self::compute_mirrored_index(raw_row, coh.rows)
                    };

                    for offset_x in -radius_x_cells..=radius_x_cells {
                        if index < total_cells && mask_out[index] {
                            let raw_col = center_x as isize + offset_x;
                            let safe_col = if is_strictly_interior {
                                raw_col as usize
                            } else {
                                Self::compute_mirrored_index(raw_col, coh.columns)
                            };

                            let gamma = coh.matrix[[safe_row, safe_col]];
                            let gamma_ok = !gamma.is_nan()
                                && gamma != coh_nodata
                                && (gamma - coh_nodata).abs() >= 1e-5
                                && gamma >= self.coherence_floor;

                            if gamma_ok {
                                meas_out[index] -= self.datum_offset_m;
                                gx_out[index] = gamma;
                            } else {
                                mask_out[index] = false;
                            }
                        }
                        index += 1;
                    }
                }
            }
        }

        // Re-sanitize NoData entries and recompute valid_count / valid_count_core
        window.finalize_and_sanitize();
        Ok(())
    }

    #[inline(always)]
    fn compute_mirrored_index(index: isize, max_dim: usize) -> usize {
        if max_dim <= 1 {
            return 0;
        }
        if index < 0 {
            ((-index) as usize).min(max_dim - 1)
        } else if index >= max_dim as isize {
            let overflow = index - max_dim as isize;
            (max_dim - 1).saturating_sub(overflow as usize)
        } else {
            index as usize
        }
    }
}
