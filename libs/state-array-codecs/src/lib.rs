pub mod parquet_codec;
pub mod zarr_codec;

use std::path::Path;
use strum::{EnumIter, EnumString, Display};
use state_array::state_io::layout_header::{ArrayLayoutHeader, HEADER_BLOCK_SIZE_BYTES};
use state_array::state_io::state_mmap::{MemoryMappedStateArray, CellRecordStatus};
use state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray;
use lightweight_statemodel::KinematicSurfaceSchema;
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::telemetry::TelemetryRecord;
use lightweight_statemodel::system_models::TimeScale;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellMeta {
    pub timestamp: i64,
    pub last_dt: f32,
    pub update_count: u32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InteropMetadata {
    pub grid_width: u64,
    pub grid_height: u64,
    pub polynomial_order: u64,
    pub kinematic_order: u64,
    pub state_dimension: u64,
    pub last_survey_timestamp: i64,
    pub spatial_resolution_x: f64,
    pub spatial_resolution_y: f64,
    pub left_anchor: f64,
    pub top_anchor: f64,
    pub epsg_code: u32,
    pub init_p_diag: f32,
    pub translation_flag: u8,
    pub time_scale_code: u8,
}

impl From<&ArrayLayoutHeader> for InteropMetadata {
    fn from(h: &ArrayLayoutHeader) -> Self {
        Self {
            grid_width: h.grid_width,
            grid_height: h.grid_height,
            polynomial_order: h.polynomial_order,
            kinematic_order: h.kinematic_order,
            state_dimension: h.state_dimension,
            last_survey_timestamp: h.last_survey_timestamp,
            spatial_resolution_x: h.spatial_resolution_x,
            spatial_resolution_y: h.spatial_resolution_y,
            left_anchor: h.left_anchor,
            top_anchor: h.top_anchor,
            epsg_code: h.epsg_code,
            init_p_diag: h.init_p_diag,
            translation_flag: h.translation_flag,
            time_scale_code: h.time_scale_code,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumIter, EnumString, Display)]
#[strum(serialize_all = "lowercase")]
pub enum DataFormat {
    Parquet,
    Zarr,
}

impl DataFormat {
    /// Extracts and matches the file extension from an arbitrary file path
    /// Safe extraction lookup to map file extensions straight to an enum variant context
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let extension = path.as_ref()
            .extension()
            .and_then(|ext| ext.to_str())
            .ok_or_else(|| "Operational Exception: Missing file extension component on target path.")?
            .to_lowercase();

        // Targets strums internal EnumString parser
        <Self as std::str::FromStr>::from_str(&extension)
            .map_err(|_| format!("Unrecognized file format exception: No encoder is registered for extension '.{}'", extension).into())
    }

    pub fn export_by_extension<P: AsRef<Path>>(
        state_path: P, 
        telemetry_path: P, 
        output_path: P
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let format = Self::from_path(&output_path)?;
        match format {
            Self::Parquet => crate::parquet_codec::ParquetStateExporter::export_to_parquet(state_path, telemetry_path, output_path),
            Self::Zarr => crate::zarr_codec::ZarrStateExporter::export_to_zarr(state_path, telemetry_path, output_path),
        }
    }

    /// Evaluates extension and immediately fires the matching pipeline
    pub fn import_by_extension<P: AsRef<Path>>(
        state_path: P, 
        telemetry_path: P, 
        input_path: P
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let format = Self::from_path(&input_path)?;
        match format {
            Self::Parquet => crate::parquet_codec::ParquetStateExporter::import_from_parquet(state_path, telemetry_path, input_path),
            Self::Zarr => crate::zarr_codec::ZarrStateExporter::import_from_zarr(state_path, telemetry_path, input_path),
        }
    }
}

pub trait DataEncoder {
    type Error: std::convert::Into<Box<dyn std::error::Error + Send + Sync>>;

    fn write_header(&mut self, meta: &InteropMetadata) -> Result<(), Self::Error>;

    fn encode_cell(
        &mut self,
        x: u32,
        y: u32,
        cell_meta: Option<CellMeta>,
        state: Option<&LightweightStateModel>,
        telemetry: Option<&TelemetryRecord>,
    ) -> Result<(), Self::Error>;

    fn finalize(self) -> Result<(), Self::Error>;
}

pub struct GeneralExporter;

impl GeneralExporter {
    pub fn run_export<P: AsRef<Path>, E: DataEncoder>(
        state_path: P,
        telemetry_path: P,
        mut encoder: E,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let state_db = MemoryMappedStateArray::open_existing(state_path)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;
        let telemetry_db = MemoryMappedTelemetryArray::open_existing(telemetry_path)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

        let meta = InteropMetadata::from(&state_db.header);
        encoder.write_header(&meta).map_err(|e| e.into())?;

        let blueprint = state_db.header.extract_order_blueprint();
        let mut cell_scratchpad = LightweightStateModel::from_schema(&blueprint);

        let expected_min_bytes = HEADER_BLOCK_SIZE_BYTES + (state_db.header.total_cells() * state_db.cell_stride_bytes);
        if state_db.mmap.len() < expected_min_bytes {
            return Err("Fatal: The provided state array cache is truncated or has a corrupt header dimension.".into());
        }

        for record_idx in state_db.header.row_major_indices() {
            let (x, y) = state_db.header.index_to_coord(record_idx);

            match state_db.read_cell_record(record_idx, &mut cell_scratchpad) {
                CellRecordStatus::Uninitialized => {
                    encoder.encode_cell(x as u32, y as u32, None, None, None).map_err(|e| e.into())?;
                }
                CellRecordStatus::Active { update_count, timestamp, last_dt } => {
                    let telemetry_record = telemetry_db.read_cell_telemetry(record_idx);
                    let c_meta = CellMeta {
                        timestamp,
                        last_dt: last_dt as f32,
                        update_count,
                    };

                    encoder.encode_cell(
                        x as u32,
                        y as u32,
                        Some(c_meta),
                        Some(&cell_scratchpad),
                        Some(&telemetry_record),
                    ).map_err(|e| e.into())?;
                }
            }
        }

        encoder.finalize().map_err(|e| e.into())?;
        Ok(())
    }
}

pub trait DataDecoder {
    type Error: std::convert::Into<Box<dyn std::error::Error + Send + Sync>>;

    /// Reads and unpacks the custom layout metadata block from the foreign file footer.
    fn read_header(&mut self) -> Result<InteropMetadata, Self::Error>;

    /// Streams tensor element blocks out of the foreign dataset.
    /// Feeds values straight back through a zero-allocation callback closure.
    fn decode_cells<F>(&mut self, cell_callback: F) -> Result<(), Self::Error>
    where
         F: FnMut(u32, u32, Option<CellMeta>, Option<&[f32]>, Option<&[f32]>, Option<&TelemetryRecord>);
}

pub struct GeneralImporter;

impl GeneralImporter {
    /// Reads arbitrary foreign formats and populates fresh memory-mapped database cache layers.
    pub fn run_import<P: AsRef<Path>, D: DataDecoder>(
        state_path: P,
        telemetry_path: P,
        mut decoder: D,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let meta = decoder.read_header().map_err(|e| e.into())?;
        
        let schema = KinematicSurfaceSchema {
            polynomial_order: meta.polynomial_order as usize,
            kinematic_order: meta.kinematic_order as usize,
            translation: meta.translation_flag != 0,
            time_scale: TimeScale::from_time_scale_code(meta.time_scale_code)
        };

        let state_db = MemoryMappedStateArray::create_new(
            state_path,
            meta.grid_width,
            meta.grid_height,
            schema,
            meta.last_survey_timestamp,
            meta.spatial_resolution_x,
            meta.spatial_resolution_y,
            meta.left_anchor,
            meta.top_anchor,
            meta.epsg_code,
            meta.init_p_diag,
        ).map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

        let telemetry_db = MemoryMappedTelemetryArray::create_new(
            telemetry_path,
            &state_db.header,
        ).map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

        let state_writer = state_db.concurrent_writer();
        let telemetry_writer = telemetry_db.concurrent_writer();

        let blueprint = state_db.header.extract_order_blueprint();
        let mut cell_scratchpad = LightweightStateModel::from_schema(&blueprint);

        // Stream data back into the dense cache structures via a zero-copy callback
        decoder.decode_cells(|x, y, cell_meta, state_vec, cov_mat, telemetry_rec| {
            if let (Some(v), Some(m)) = (state_vec, cov_mat) {
                for i in 0..meta.state_dimension as usize {
                    cell_scratchpad.x[i] = v[i] as f64;
                }
                let mut slice_idx = 0;
                for r in 0..meta.state_dimension as usize {
                    for c in 0..meta.state_dimension as usize {
                        cell_scratchpad.p[(r, c)] = m[slice_idx] as f64;
                        slice_idx += 1;
                    }
                }

                let c_meta = cell_meta.unwrap_or(CellMeta {
                    timestamp: meta.last_survey_timestamp,
                    last_dt: 0.0,
                    update_count: 1,
                });

                let record_idx = state_db.header.coord_to_index(x as usize, y as usize);
                state_writer.write_cell_record(
                    record_idx,
                    &cell_scratchpad,
                    c_meta.timestamp,
                    c_meta.last_dt as f64,
                    c_meta.update_count.max(1),
                );

                let t_record = telemetry_rec.copied().unwrap_or_else(TelemetryRecord::default);
                telemetry_writer.write_cell_telemetry(record_idx, t_record);
            }
        }).map_err(|e| e.into())?;

        state_db.flush_to_disk().map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;
        telemetry_db.flush_to_disk().map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

        Ok(())
    }
}
