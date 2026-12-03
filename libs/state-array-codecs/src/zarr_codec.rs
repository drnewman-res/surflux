use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use zarrs::array::{Array, ArrayBuilder, FillValue, ArraySubset};
use zarrs::array::builder::ArrayBuilderChunkGridMetadata;
use zarrs::array::codec::ZstdCodec;
use zarrs::filesystem::FilesystemStore;
use zarrs::group::GroupBuilder;
use zarrs::storage::ReadableWritableListableStorageTraits;

use crate::{DataEncoder, InteropMetadata, CellMeta};
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::telemetry::TelemetryRecord;

const TELEMETRY_CHANNELS: u64 = TelemetryRecord::FIELD_COUNT as u64;
const ZARR_CHUNK: u64 = 128;
const MAX_ZARR_WORKERS: usize = 8;

struct ZarrTileScratch {
    s_tile: Vec<f32>,
    p_tile: Vec<f32>,
    t_tile: Vec<f32>,
    dt_tile: Vec<f32>,
    ts_tile: Vec<i64>,
    cnt_tile: Vec<u32>,
    cell: LightweightStateModel,
}

impl ZarrTileScratch {
    fn new(
        tile_cells: usize,
        dim: usize,
        tel_channels: usize,
        blueprint: &lightweight_statemodel::KinematicSurfaceSchema,
    ) -> Self {
        Self {
            s_tile: vec![f32::NAN; tile_cells * dim],
            p_tile: vec![f32::NAN; tile_cells * dim * dim],
            t_tile: vec![f32::NAN; tile_cells * tel_channels],
            dt_tile: vec![f32::NAN; tile_cells],
            ts_tile: vec![0i64; tile_cells],
            cnt_tile: vec![0u32; tile_cells],
            cell: LightweightStateModel::from_schema(blueprint),
        }
    }

    fn reset(&mut self) {
        self.s_tile.fill(f32::NAN);
        self.p_tile.fill(f32::NAN);
        self.t_tile.fill(f32::NAN);
        self.dt_tile.fill(f32::NAN);
        self.ts_tile.fill(0);
        self.cnt_tile.fill(0);
    }
}

pub struct ZarrStateExporter;

impl ZarrStateExporter {
    pub fn export_to_zarr<P: AsRef<Path>>(
        state_path: P,
        telemetry_path: P,
        zarr_dir_path: P,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let state_db = state_array::state_io::state_mmap::MemoryMappedStateArray::open_existing(state_path)?;
        let telemetry_db = state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray::open_existing(telemetry_path)?;

        let meta = InteropMetadata::from(&state_db.header);
        let width = meta.grid_width;
        let height = meta.grid_height;
        let dim = meta.state_dimension as usize;
        let chunk = ZARR_CHUNK;

        let store: Arc<dyn ReadableWritableListableStorageTraits> =
            Arc::new(FilesystemStore::new(zarr_dir_path.as_ref())?);
        let mut root_group = GroupBuilder::new().build(store.clone(), "/")?;
        root_group.attributes_mut().insert("interop_header_json".to_string(), serde_json::to_value(&meta)?);
        root_group.store_metadata()?;

        let compressor = Arc::new(ZstdCodec::new(3, false));
        let f32_type = zarrs::array::data_type::float32();
        let i64_type = zarrs::array::data_type::int64();
        let u32_type = zarrs::array::data_type::uint32();

        let s_arr = ArrayBuilder::new(
            vec![height, width, dim as u64],
            ArrayBuilderChunkGridMetadata::from(vec![chunk, chunk, dim as u64]),
            f32_type.clone(),
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/state_vectors")?;

        let p_arr = ArrayBuilder::new(
            vec![height, width, dim as u64, dim as u64],
            ArrayBuilderChunkGridMetadata::from(vec![chunk, chunk, dim as u64, dim as u64]),
            f32_type.clone(),
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/covariance_matrices")?;

        let t_arr = ArrayBuilder::new(
            vec![height, width, TELEMETRY_CHANNELS],
            ArrayBuilderChunkGridMetadata::from(vec![chunk, chunk, TELEMETRY_CHANNELS]),
            f32_type.clone(),
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/telemetry")?;

        let dt_arr = ArrayBuilder::new(
            vec![height, width],
            ArrayBuilderChunkGridMetadata::from(vec![chunk, chunk]),
            f32_type,
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/last_dt")?;

        let ts_arr = ArrayBuilder::new(
            vec![height, width],
            ArrayBuilderChunkGridMetadata::from(vec![chunk, chunk]),
            i64_type,
            FillValue::from(0i64),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/timestamp")?;

        let cnt_arr = ArrayBuilder::new(
            vec![height, width],
            ArrayBuilderChunkGridMetadata::from(vec![chunk, chunk]),
            u32_type,
            FillValue::from(0u32),
        ).bytes_to_bytes_codecs(vec![compressor]).build(store.clone(), "/update_count")?;

        s_arr.store_metadata()?;
        p_arr.store_metadata()?;
        t_arr.store_metadata()?;
        dt_arr.store_metadata()?;
        ts_arr.store_metadata()?;
        cnt_arr.store_metadata()?;

        let tile_cells = (chunk * chunk) as usize;
        let blueprint = state_db.header.extract_order_blueprint();
        let chunks_y = height.div_ceil(chunk);
        let chunks_x = width.div_ceil(chunk);

        let chunk_coords: Vec<(u64, u64)> = (0..chunks_y)
            .flat_map(|cy| (0..chunks_x).map(move |cx| (cy, cx)))
            .collect();

        let num_workers = rayon::current_num_threads().clamp(1, MAX_ZARR_WORKERS);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_workers)
            .build()
            .map_err(|e| format!("Failed to build bounded Zarr export thread pool: {e}"))?;

        pool.install(|| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            chunk_coords.par_iter().try_for_each_init(
                || ZarrTileScratch::new(tile_cells, dim, TELEMETRY_CHANNELS as usize, &blueprint),
                |scratch, &(cy, cx)| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                    scratch.reset();

                    let y0 = cy * chunk;
                    let x0 = cx * chunk;
                    let y_end = (y0 + chunk).min(height);
                    let x_end = (x0 + chunk).min(width);

                    for y in y0..y_end {
                        let local_y = (y - y0) as usize;
                        for x in x0..x_end {
                            let local_x = (x - x0) as usize;
                            let tile_idx = local_y * (chunk as usize) + local_x;
                            let rec_idx = state_db.header.coord_to_index(x as usize, y as usize);

                            if let state_array::state_io::state_mmap::CellRecordStatus::Active {
                                update_count,
                                timestamp,
                                last_dt,
                            } = state_db.read_cell_record(rec_idx, &mut scratch.cell)
                            {
                                scratch.dt_tile[tile_idx] = last_dt as f32;
                                scratch.ts_tile[tile_idx] = timestamp;
                                scratch.cnt_tile[tile_idx] = update_count;

                                let s_off = tile_idx * dim;
                                for i in 0..dim {
                                    scratch.s_tile[s_off + i] = scratch.cell.x[i] as f32;
                                }

                                let p_off = tile_idx * dim * dim;
                                for (i, &val) in scratch.cell.p.as_slice().iter().enumerate() {
                                    scratch.p_tile[p_off + i] = val as f32;
                                }

                                let tel = telemetry_db.read_cell_telemetry(rec_idx);
                                let t_off = tile_idx * TELEMETRY_CHANNELS as usize;
                                scratch.t_tile[t_off] = tel.nis;
                                scratch.t_tile[t_off + 1] = tel.d_kl;
                                scratch.t_tile[t_off + 2] = tel.rmse;
                                scratch.t_tile[t_off + 3] = tel.alpha;
                                scratch.t_tile[t_off + 4] = tel.state_discrepancy;
                                scratch.t_tile[t_off + 5] = tel.valid_obs_count as f32;
                                scratch.t_tile[t_off + 6] = tel.iekf_iterations as f32;
                            }
                        }
                    }

                    s_arr.store_chunk(&[cy, cx, 0], scratch.s_tile.as_slice())?;
                    p_arr.store_chunk(&[cy, cx, 0, 0], scratch.p_tile.as_slice())?;
                    t_arr.store_chunk(&[cy, cx, 0], scratch.t_tile.as_slice())?;
                    dt_arr.store_chunk(&[cy, cx], scratch.dt_tile.as_slice())?;
                    ts_arr.store_chunk(&[cy, cx], scratch.ts_tile.as_slice())?;
                    cnt_arr.store_chunk(&[cy, cx], scratch.cnt_tile.as_slice())?;

                    Ok(())
                },
            )
        })?;

        Ok(())
    }
}

pub struct ZarrEncoder {
    dir_path: std::path::PathBuf,
    chunk_size: u64,
    dim: u64,
    width: u64,
    height: u64,
    
    state_array: Option<Array<dyn ReadableWritableListableStorageTraits>>,
    cov_array: Option<Array<dyn ReadableWritableListableStorageTraits>>,
    telemetry_array: Option<Array<dyn ReadableWritableListableStorageTraits>>,
    dt_array: Option<Array<dyn ReadableWritableListableStorageTraits>>,
    ts_array: Option<Array<dyn ReadableWritableListableStorageTraits>>,
    cnt_array: Option<Array<dyn ReadableWritableListableStorageTraits>>,
    
    current_chunk_y: u64,
    state_buffer: Vec<f32>,
    cov_buffer: Vec<f32>,
    telemetry_buffer: Vec<f32>,
    dt_buffer: Vec<f32>,
    ts_buffer: Vec<i64>,
    cnt_buffer: Vec<u32>,
}

impl ZarrEncoder {
    pub fn new<P: AsRef<Path>>(dir_path: P, chunk_size: u64) -> Self {
        Self {
            dir_path: dir_path.as_ref().to_path_buf(),
            chunk_size,
            dim: 0,
            width: 0,
            height: 0,
            state_array: None,
            cov_array: None,
            telemetry_array: None,
            dt_array: None,
            ts_array: None,
            cnt_array: None,
            current_chunk_y: 0,
            state_buffer: Vec::new(),
            cov_buffer: Vec::new(),
            telemetry_buffer: Vec::new(),
            dt_buffer: Vec::new(),
            ts_buffer: Vec::new(),
            cnt_buffer: Vec::new(),
        }
    }

    fn flush_row_group(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if self.state_buffer.is_empty() { return Ok(()); }

        let s_arr = self.state_array.as_ref().ok_or("Zarr state array uninitialized")?;
        let p_arr = self.cov_array.as_ref().ok_or("Zarr covariance array uninitialized")?;
        let t_arr = self.telemetry_array.as_ref().ok_or("Zarr telemetry array uninitialized")?;
        let dt_arr = self.dt_array.as_ref().ok_or("Zarr last_dt array uninitialized")?;
        let ts_arr = self.ts_array.as_ref().ok_or("Zarr timestamp array uninitialized")?;
        let cnt_arr = self.cnt_array.as_ref().ok_or("Zarr update_count array uninitialized")?;

        let rows_in_buffer = (self.state_buffer.len() as u64) / (self.width * self.dim);

        let s_subset = ArraySubset::new_with_start_shape(vec![self.current_chunk_y, 0, 0], vec![rows_in_buffer, self.width, self.dim])?;
        let p_subset = ArraySubset::new_with_start_shape(vec![self.current_chunk_y, 0, 0, 0], vec![rows_in_buffer, self.width, self.dim, self.dim])?;
        let t_subset = ArraySubset::new_with_start_shape(vec![self.current_chunk_y, 0, 0], vec![rows_in_buffer, self.width, TELEMETRY_CHANNELS])?;
        let meta_subset = ArraySubset::new_with_start_shape(vec![self.current_chunk_y, 0], vec![rows_in_buffer, self.width])?;

        s_arr.store_array_subset(&s_subset, self.state_buffer.as_slice())?;
        p_arr.store_array_subset(&p_subset, self.cov_buffer.as_slice())?;
        t_arr.store_array_subset(&t_subset, self.telemetry_buffer.as_slice())?;
        dt_arr.store_array_subset(&meta_subset, self.dt_buffer.as_slice())?;
        ts_arr.store_array_subset(&meta_subset, self.ts_buffer.as_slice())?;
        cnt_arr.store_array_subset(&meta_subset, self.cnt_buffer.as_slice())?;

        self.state_buffer.clear();
        self.cov_buffer.clear();
        self.telemetry_buffer.clear();
        self.dt_buffer.clear();
        self.ts_buffer.clear();
        self.cnt_buffer.clear();
        
        self.current_chunk_y += rows_in_buffer;
        Ok(())
    }
}

impl DataEncoder for ZarrEncoder {
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn write_header(&mut self, meta: &InteropMetadata) -> Result<(), Self::Error> {
        self.width = meta.grid_width;
        self.height = meta.grid_height;
        self.dim = meta.state_dimension;

        let store: Arc<dyn ReadableWritableListableStorageTraits> = Arc::new(FilesystemStore::new(&self.dir_path)?);
        
        let mut root_group = GroupBuilder::new().build(store.clone(), "/")?;
        root_group.attributes_mut().insert("interop_header_json".to_string(), serde_json::to_value(meta)?);
        root_group.store_metadata()?;

        let compressor = Arc::new(ZstdCodec::new(3, false));
        let f32_type = zarrs::array::data_type::float32();
        let i64_type = zarrs::array::data_type::int64();
        let u32_type = zarrs::array::data_type::uint32();
        
        let state_chunks: Vec<u64> = vec![self.chunk_size, self.chunk_size, self.dim];
        let cov_chunks: Vec<u64> = vec![self.chunk_size, self.chunk_size, self.dim, self.dim];
        let tel_chunks: Vec<u64> = vec![self.chunk_size, self.chunk_size, TELEMETRY_CHANNELS];
        let meta_chunks: Vec<u64> = vec![self.chunk_size, self.chunk_size];

        self.state_array = Some(ArrayBuilder::new(
            vec![self.height, self.width, self.dim],
            ArrayBuilderChunkGridMetadata::from(state_chunks),
            f32_type.clone(),
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/state_vectors")?);

        self.cov_array = Some(ArrayBuilder::new(
            vec![self.height, self.width, self.dim, self.dim],
            ArrayBuilderChunkGridMetadata::from(cov_chunks),
            f32_type.clone(),
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/covariance_matrices")?);

        self.telemetry_array = Some(ArrayBuilder::new(
            vec![self.height, self.width, TELEMETRY_CHANNELS],
            ArrayBuilderChunkGridMetadata::from(tel_chunks),
            f32_type.clone(),
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/telemetry")?);

        self.dt_array = Some(ArrayBuilder::new(
            vec![self.height, self.width],
            ArrayBuilderChunkGridMetadata::from(meta_chunks.clone()),
            f32_type,
            FillValue::from(f32::NAN),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/last_dt")?);

        self.ts_array = Some(ArrayBuilder::new(
            vec![self.height, self.width],
            ArrayBuilderChunkGridMetadata::from(meta_chunks.clone()),
            i64_type,
            FillValue::from(0i64),
        ).bytes_to_bytes_codecs(vec![compressor.clone()]).build(store.clone(), "/timestamp")?);

        self.cnt_array = Some(ArrayBuilder::new(
            vec![self.height, self.width],
            ArrayBuilderChunkGridMetadata::from(meta_chunks),
            u32_type,
            FillValue::from(0u32),
        ).bytes_to_bytes_codecs(vec![compressor]).build(store.clone(), "/update_count")?);

        self.state_array.as_ref().unwrap().store_metadata()?;
        self.cov_array.as_ref().unwrap().store_metadata()?;
        self.telemetry_array.as_ref().unwrap().store_metadata()?;
        self.dt_array.as_ref().unwrap().store_metadata()?;
        self.ts_array.as_ref().unwrap().store_metadata()?;
        self.cnt_array.as_ref().unwrap().store_metadata()?;

        let capacity_factor = (self.width * self.chunk_size) as usize;
        self.state_buffer = Vec::with_capacity(capacity_factor * self.dim as usize);
        self.cov_buffer = Vec::with_capacity(capacity_factor * (self.dim * self.dim) as usize);
        self.telemetry_buffer = Vec::with_capacity(capacity_factor * TELEMETRY_CHANNELS as usize);
        self.dt_buffer = Vec::with_capacity(capacity_factor);
        self.ts_buffer = Vec::with_capacity(capacity_factor);
        self.cnt_buffer = Vec::with_capacity(capacity_factor);

        Ok(())
    }

    fn encode_cell(
        &mut self,
        _x: u32,
        _y: u32,
        cell_meta: Option<CellMeta>,
        state: Option<&LightweightStateModel>,
        telemetry: Option<&TelemetryRecord>,
    ) -> Result<(), Self::Error> {
        match cell_meta {
            Some(cm) => {
                self.dt_buffer.push(cm.last_dt);
                self.ts_buffer.push(cm.timestamp);
                self.cnt_buffer.push(cm.update_count);
            }
            None => {
                self.dt_buffer.push(f32::NAN);
                self.ts_buffer.push(0);
                self.cnt_buffer.push(0);
            }
        }

        match state {
            Some(model) => {
                for i in 0..self.dim as usize {
                    self.state_buffer.push(model.x[i] as f32);
                }
                for &val in model.p.as_slice() {
                    self.cov_buffer.push(val as f32);
                }
            }
            None => {
                for _ in 0..self.dim { self.state_buffer.push(f32::NAN); }
                for _ in 0..(self.dim * self.dim) { self.cov_buffer.push(f32::NAN); }
            }
        }

        match telemetry {
            Some(t) => {
                self.telemetry_buffer.push(t.nis);
                self.telemetry_buffer.push(t.d_kl);
                self.telemetry_buffer.push(t.rmse);
                self.telemetry_buffer.push(t.alpha);
                self.telemetry_buffer.push(t.state_discrepancy);
                self.telemetry_buffer.push(t.valid_obs_count as f32);
                self.telemetry_buffer.push(t.iekf_iterations as f32);
            }
            None => {
                for _ in 0..TELEMETRY_CHANNELS {
                    self.telemetry_buffer.push(f32::NAN);
                }
            }
        }

        let total_cells_buffered = (self.telemetry_buffer.len() as u64) / TELEMETRY_CHANNELS;
        if total_cells_buffered >= (self.width * self.chunk_size) {
            self.flush_row_group()?;
        }

        Ok(())
    }

    fn finalize(mut self) -> Result<(), Self::Error> {
        self.flush_row_group()?;
        Ok(())
    }
}

impl ZarrStateExporter {
    pub fn import_from_zarr<P: AsRef<Path>>(
        state_path: P,
        telemetry_path: P,
        zarr_dir_path: P,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let store: Arc<dyn ReadableWritableListableStorageTraits> =
            Arc::new(FilesystemStore::new(zarr_dir_path.as_ref())?);
        let root_group = zarrs::group::Group::open(store.clone(), "/")?;
        let json_meta = root_group
            .attributes()
            .get("interop_header_json")
            .ok_or("Root group is missing the custom interop_header_json attributes tag.")?;
        let meta: InteropMetadata = serde_json::from_value(json_meta.clone())?;

        let schema = lightweight_statemodel::KinematicSurfaceSchema {
            polynomial_order: meta.polynomial_order as usize,
            kinematic_order: meta.kinematic_order as usize,
            translation: meta.translation_flag != 0,
            time_scale: lightweight_statemodel::system_models::TimeScale::from_time_scale_code(
                meta.time_scale_code,
            ),
        };

        let state_db = state_array::state_io::state_mmap::MemoryMappedStateArray::create_new(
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
        )?;

        let telemetry_db = state_array::state_io::telemetry_mmap::MemoryMappedTelemetryArray::create_new(
            telemetry_path,
            &state_db.header,
        )?;

        let state_writer = state_db.concurrent_writer();
        let telemetry_writer = telemetry_db.concurrent_writer();

        let s_arr = Array::open(store.clone(), "/state_vectors")?;
        let p_arr = Array::open(store.clone(), "/covariance_matrices")?;
        let t_arr = Array::open(store.clone(), "/telemetry")?;
        let dt_arr = Array::open(store.clone(), "/last_dt").ok();
        let ts_arr = Array::open(store.clone(), "/timestamp").ok();
        let cnt_arr = Array::open(store, "/update_count").ok();

        let height = meta.grid_height;
        let width = meta.grid_width;
        let dim = meta.state_dimension as usize;
        let tel_channels = t_arr.shape()[2] as usize;

        let s_chunk_shape = s_arr.chunk_shape(&[0, 0, 0])?;
        let chunk_h = s_chunk_shape[0].get();
        let chunk_w = s_chunk_shape[1].get();

        let chunks_y = height.div_ceil(chunk_h);
        let chunks_x = width.div_ceil(chunk_w);
        let blueprint = state_db.header.extract_order_blueprint();

        let chunk_coords: Vec<(u64, u64)> = (0..chunks_y)
            .flat_map(|cy| (0..chunks_x).map(move |cx| (cy, cx)))
            .collect();

        let num_workers = rayon::current_num_threads().clamp(1, MAX_ZARR_WORKERS);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_workers)
            .build()
            .map_err(|e| format!("Failed to build bounded Zarr import thread pool: {e}"))?;

        pool.install(|| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            chunk_coords.par_iter().try_for_each_init(
                || LightweightStateModel::from_schema(&blueprint),
                |cell_scratchpad, &(cy, cx)| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                    let s_tile: Vec<f32> = s_arr.retrieve_chunk(&[cy, cx, 0])?;
                    let p_tile: Vec<f32> = p_arr.retrieve_chunk(&[cy, cx, 0, 0])?;
                    let t_tile: Vec<f32> = t_arr.retrieve_chunk(&[cy, cx, 0])?;
                    let dt_tile: Option<Vec<f32>> = dt_arr.as_ref().map(|a| a.retrieve_chunk(&[cy, cx])).transpose()?;
                    let ts_tile: Option<Vec<i64>> = ts_arr.as_ref().map(|a| a.retrieve_chunk(&[cy, cx])).transpose()?;
                    let cnt_tile: Option<Vec<u32>> = cnt_arr.as_ref().map(|a| a.retrieve_chunk(&[cy, cx])).transpose()?;

                    let y0 = cy * chunk_h;
                    let x0 = cx * chunk_w;
                    let y_end = (y0 + chunk_h).min(height);
                    let x_end = (x0 + chunk_w).min(width);

                    for y in y0..y_end {
                        let local_y = (y - y0) as usize;
                        for x in x0..x_end {
                            let local_x = (x - x0) as usize;
                            let tile_idx = local_y * (chunk_w as usize) + local_x;

                            let s_off = tile_idx * dim;
                            if s_tile[s_off].is_nan() {
                                continue;
                            }

                            for i in 0..dim {
                                cell_scratchpad.x[i] = s_tile[s_off + i] as f64;
                            }
                            let p_off = tile_idx * dim * dim;
                            let mut p_idx = 0;
                            for r in 0..dim {
                                for c in 0..dim {
                                    cell_scratchpad.p[(r, c)] = p_tile[p_off + p_idx] as f64;
                                    p_idx += 1;
                                }
                            }

                            let t_off = tile_idx * tel_channels;
                            let tel_rec = TelemetryRecord {
                                nis: t_tile[t_off],
                                d_kl: t_tile[t_off + 1],
                                rmse: t_tile[t_off + 2],
                                alpha: if tel_channels > 3 && !t_tile[t_off + 3].is_nan() { t_tile[t_off + 3] } else { 1.0 },
                                state_discrepancy: if tel_channels > 4 && !t_tile[t_off + 4].is_nan() { t_tile[t_off + 4] } else { 0.0 },
                                valid_obs_count: if tel_channels > 5 && !t_tile[t_off + 5].is_nan() { t_tile[t_off + 5] as u16 } else { 0 },
                                iekf_iterations: if tel_channels > 6 && !t_tile[t_off + 6].is_nan() { t_tile[t_off + 6] as u16 } else { 0 },
                            };

                            let cell_dt = dt_tile.as_ref().map(|t| t[tile_idx] as f64).filter(|v| v.is_finite()).unwrap_or(0.0);
                            let cell_ts = ts_tile.as_ref().map(|t| t[tile_idx]).filter(|&v| v > 0).unwrap_or(meta.last_survey_timestamp);
                            let cell_cnt = cnt_tile.as_ref().map(|t| t[tile_idx]).filter(|&v| v > 0).unwrap_or(1);

                            let record_idx = state_db.header.coord_to_index(x as usize, y as usize);
                            state_writer.write_cell_record(
                                record_idx,
                                cell_scratchpad,
                                cell_ts,
                                cell_dt,
                                cell_cnt,
                            );
                            telemetry_writer.write_cell_telemetry(record_idx, tel_rec);
                        }
                    }

                    Ok(())
                },
            )
        })?;

        state_db.flush_to_disk()?;
        telemetry_db.flush_to_disk()?;
        Ok(())
    }
}

pub struct ZarrDecoder {
    dir_path: std::path::PathBuf,
}

impl ZarrDecoder {
    pub fn new<P: AsRef<Path>>(dir_path: P) -> Self {
        Self { dir_path: dir_path.as_ref().to_path_buf() }
    }
}

impl crate::DataDecoder for ZarrDecoder {
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn read_header(&mut self) -> Result<InteropMetadata, Self::Error> {
        let store: Arc<dyn ReadableWritableListableStorageTraits> = Arc::new(FilesystemStore::new(&self.dir_path)?);
        let root_group = zarrs::group::Group::open(store, "/")?;
        let json_meta = root_group.attributes().get("interop_header_json")
            .ok_or("Root group is missing the custom interop_header_json attributes tag.")?;
        
        let meta: InteropMetadata = serde_json::from_value(json_meta.clone())?;
        Ok(meta)
    }

    fn decode_cells<F>(&mut self, mut cell_callback: F) -> Result<(), Self::Error>
    where
        F: FnMut(u32, u32, Option<CellMeta>, Option<&[f32]>, Option<&[f32]>, Option<&TelemetryRecord>),
    {
        let store: Arc<dyn ReadableWritableListableStorageTraits> = Arc::new(FilesystemStore::new(&self.dir_path)?);
        let root_group = zarrs::group::Group::open(store.clone(), "/")?;
        let header_meta: InteropMetadata = serde_json::from_value(
            root_group
                .attributes()
                .get("interop_header_json")
                .ok_or("Root group is missing the custom interop_header_json attributes tag.")?
                .clone(),
        )?;

        let s_arr = Array::open(store.clone(), "/state_vectors")?;
        let p_arr = Array::open(store.clone(), "/covariance_matrices")?;
        let t_arr = Array::open(store.clone(), "/telemetry")?;
        let dt_arr = Array::open(store.clone(), "/last_dt").ok();
        let ts_arr = Array::open(store.clone(), "/timestamp").ok();
        let cnt_arr = Array::open(store, "/update_count").ok();

        let shape = s_arr.shape();
        let height = shape[0];
        let width = shape[1];
        let dim = shape[2];
        let tel_channels = t_arr.shape()[2] as usize;

        let state_data: Vec<f32> = s_arr.retrieve_array_subset(&s_arr.subset_all())?;
        let cov_data: Vec<f32> = p_arr.retrieve_array_subset(&p_arr.subset_all())?;
        let telemetry_data: Vec<f32> = t_arr.retrieve_array_subset(&t_arr.subset_all())?;
        let dt_data: Option<Vec<f32>> = dt_arr.as_ref().map(|a| a.retrieve_array_subset(&a.subset_all())).transpose()?;
        let ts_data: Option<Vec<i64>> = ts_arr.as_ref().map(|a| a.retrieve_array_subset(&a.subset_all())).transpose()?;
        let cnt_data: Option<Vec<u32>> = cnt_arr.as_ref().map(|a| a.retrieve_array_subset(&a.subset_all())).transpose()?;

        let mut s_idx = 0;
        let mut p_idx = 0;
        let mut t_idx = 0;
        let mut cell_idx = 0;

        for y in 0..height {
            for x in 0..width {
                let s_slice = &state_data[s_idx..(s_idx + dim as usize)];
                let p_slice = &cov_data[p_idx..(p_idx + (dim * dim) as usize)];
                let t_slice = &telemetry_data[t_idx..(t_idx + tel_channels)];

                s_idx += dim as usize;
                p_idx += (dim * dim) as usize;
                t_idx += tel_channels;
                let cur_cell = cell_idx;
                cell_idx += 1;

                if s_slice[0].is_nan() {
                    cell_callback(x as u32, y as u32, None, None, None, None);
                } else {
                    let c_meta = CellMeta {
                        timestamp: ts_data.as_ref().map(|v| v[cur_cell]).filter(|&t| t > 0).unwrap_or(header_meta.last_survey_timestamp),
                        last_dt: dt_data.as_ref().map(|v| v[cur_cell]).filter(|v| v.is_finite()).unwrap_or(0.0),
                        update_count: cnt_data.as_ref().map(|v| v[cur_cell]).filter(|&c| c > 0).unwrap_or(1),
                    };

                    let telemetry_record = TelemetryRecord {
                        nis: t_slice[0],
                        d_kl: t_slice[1],
                        rmse: t_slice[2],
                        alpha: if tel_channels > 3 && !t_slice[3].is_nan() { t_slice[3] } else { 1.0 },
                        state_discrepancy: if tel_channels > 4 && !t_slice[4].is_nan() { t_slice[4] } else { 0.0 },
                        valid_obs_count: if tel_channels > 5 && !t_slice[5].is_nan() { t_slice[5] as u16 } else { 0 },
                        iekf_iterations: if tel_channels > 6 && !t_slice[6].is_nan() { t_slice[6] as u16 } else { 0 },
                    };
                    cell_callback(x as u32, y as u32, Some(c_meta), Some(s_slice), Some(p_slice), Some(&telemetry_record));
                }
            }
        }

        Ok(())
    }
}
