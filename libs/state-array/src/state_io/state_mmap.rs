use std::fs::OpenOptions;
use std::path::Path;
use memmap2::MmapMut;

use lightweight_statemodel::system_models::KinematicSurfaceSchema;
use lightweight_statemodel::state_models::LightweightStateModel;
use crate::state_io::layout_header::ArrayLayoutHeader;
use super::StorageError;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellRecordStatus {
    /// Cell has never been updated (update_count == 0); state vector and covariance were skipped.
    Uninitialized,
    /// Cell has active state; state vector, covariance, last_dt, and timestamp were populated.
    Active {
        update_count: u32,
        last_dt: f64,
        timestamp: i64,
    },
}

pub struct MemoryMappedStateArray {
    pub header: ArrayLayoutHeader,
    pub cell_stride_bytes: usize,
    pub mmap: MmapMut,
}

pub struct ConcurrentStateArrayWriter {
    data_ptr: *mut u8,
    header: ArrayLayoutHeader,
}

unsafe impl Send for ConcurrentStateArrayWriter {}
unsafe impl Sync for ConcurrentStateArrayWriter {}

impl MemoryMappedStateArray {
    pub fn create_new<P: AsRef<Path>>(
        path: P,
        width: u64,
        height: u64,
        order: KinematicSurfaceSchema,
        timestamp: i64,
        spacing_x: f64,
        spacing_y: f64,
        left_anchor: f64,
        top_anchor: f64,
        epsg: u32,
        init_p_diag: f32,
    ) -> Result<Self, std::io::Error> {
        let header = ArrayLayoutHeader::new(
            width, height,
            order.polynomial_order as u64,
            order.kinematic_order as u64,
            order.calculate_total_state_dimension() as u64,
            timestamp, spacing_x, spacing_y, 
            left_anchor, top_anchor, epsg,
            if order.translation { 1 } else { 0 },
            order.time_scale.to_time_scale_code(),
            init_p_diag,
            false,
        );
        let cell_stride_bytes = header.calculate_cell_stride_bytes();
        let payload_bytes = header.total_cells() * cell_stride_bytes;
        let total_size = crate::state_io::layout_header::HEADER_BLOCK_SIZE_BYTES as u64 + payload_bytes as u64;

        let existed = path.as_ref().exists();

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path.as_ref())?;


        file.set_len(total_size)?;
        header.write_to_file(&mut file)?;
        
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        if existed {
            mmap[crate::state_io::layout_header::HEADER_BLOCK_SIZE_BYTES..].fill(0);
        }

        Ok(Self { header, cell_stride_bytes, mmap })
    }

    pub fn open_existing<P: AsRef<Path>>(path: P) -> Result<Self, StorageError> {
        let (header, file) = ArrayLayoutHeader::open_from_path(path, false)?;

        if header.spatial_resolution_x <= 1e-10 || header.spatial_resolution_y <= 1e-10 {
            return Err(StorageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Fatal: Invalid spatial grid resolution detected (X: {}, Y: {}). Continuous spacing must be greater than zero.",
                    header.spatial_resolution_x, header.spatial_resolution_y
                )
            )));
        }

        let mmap = unsafe { memmap2::MmapMut::map_mut(&file)? };
        
        let cell_stride_bytes = header.calculate_cell_stride_bytes();

        Ok(Self { header, cell_stride_bytes, mmap })
    }

    #[inline]
    pub fn read_cell_record(&self, record_index: usize, cell: &mut LightweightStateModel) -> CellRecordStatus {
        let base_offset = self.header.calculate_state_data_offset(record_index);
        let record_slice = &self.mmap[base_offset..base_offset + self.cell_stride_bytes];

        let update_count = u32::from_le_bytes(record_slice[0..4].try_into().unwrap());
        if update_count == 0 {
            return CellRecordStatus::Uninitialized;
        }

        let last_dt = f32::from_le_bytes(record_slice[4..8].try_into().unwrap()) as f64;
        let timestamp = i64::from_le_bytes(record_slice[8..16].try_into().unwrap());

        let dim = cell.x.len();
        let x_ptr = unsafe { record_slice.as_ptr().add(16) as *const f32 };
        for i in 0..dim {
            cell.x[i] = unsafe { *x_ptr.add(i) } as f64;
        }

        let p_offset = 16 + (dim * 4);
        let p_ptr = unsafe { record_slice.as_ptr().add(p_offset) as *const f32 };
        let mut idx = 0;
        for r in 0..dim {
            for c in 0..=r {
                let val = unsafe { *p_ptr.add(idx) } as f64;
                cell.p[(r, c)] = val;
                cell.p[(c, r)] = val;
                idx += 1;
            }
        }

        // Row-wise Gershgorin IEEE-754 f32 quantization margin on the diafgonal
        // so f32 -> f64 covariance reload is provably positive-definite for any dimension D.
        let half_eps32 = 0.5 * (f32::EPSILON as f64);
        for i in 0..dim {
            let mut row_abs_sum = 0.0_f64;
            for j in 0..dim {
                row_abs_sum += cell.p[(i, j)].abs();
            }
            cell.p[(i, i)] += half_eps32 * row_abs_sum;
        }

        CellRecordStatus::Active {
            update_count,
            last_dt,
            timestamp,
        }
    }

    pub fn update_last_survey_timestamp(&mut self, timestamp: i64) {
        self.header.last_survey_timestamp = timestamp;
        self.header.write_to_slice(&mut self.mmap);
    }

    pub fn concurrent_writer(&self) -> ConcurrentStateArrayWriter {
        ConcurrentStateArrayWriter {
            data_ptr: self.mmap.as_ptr() as *mut u8,
            header: self.header,
        }
    }

    pub fn flush_to_disk(&self) -> Result<(), std::io::Error> {
        self.mmap.flush()
    }

    /// Reads and prints the state vector (`x`), covariance matrix (`P`), and metadata
    /// for a given `(row, col)` grid coordinate to stdout.
    pub fn inspect(&self, row: usize, col: usize) -> Result<CellRecordStatus, StorageError> {
        let width = self.header.grid_width as usize;
        let height = self.header.grid_height as usize;

        if col >= width || row >= height {
            return Err(StorageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Coordinates (row: {}, col: {}) out of bounds for grid ({} rows x {} cols)",
                    row, col, height, width
                ),
            )));
        }

        let record_index = self.header.coord_to_index(col, row);
        let schema = self.header.extract_order_blueprint();
        let mut cell = LightweightStateModel::from_schema(&schema);
        let status = self.read_cell_record(record_index, &mut cell);

        println!("=== State Cell Inspection [Row: {}, Col: {} | Index: {}] ===", row, col, record_index);
        match status {
            CellRecordStatus::Uninitialized => {
                println!("Status: Uninitialized (update_count = 0)");
            }
            CellRecordStatus::Active { update_count, last_dt, timestamp } => {
                println!("Status: Active | Updates: {} | Last Timestamp: {} | Time Delta {}", update_count, timestamp, last_dt);
                println!("State Vector (x) [dim = {}]:", cell.x.len());
                println!("{:.6}", cell.x);
                println!("Covariance Matrix (P) [{}x{}]:", cell.p.nrows(), cell.p.ncols());
                println!("{:.6}", cell.p);
            }
        }
        println!("===============================================================");

        Ok(status)
    }
}

impl ConcurrentStateArrayWriter {
    #[inline]
    pub fn write_cell_record(
        &self,
        record_index: usize,
        cell: &LightweightStateModel,
        timestamp: i64,
        last_dt: f64,
        new_update_count: u32,
    ) {
        let layout = self.header.resolve_stride_layout(record_index);
        let dim = cell.x.len();

        unsafe {
            let ts_ptr = self.data_ptr.add(layout.timestamp_offset) as *mut i64;
            *ts_ptr = timestamp.to_le();

            let count_ptr = self.data_ptr.add(layout.counter_offset) as *mut u32;
            *count_ptr = new_update_count.to_le();

            let dt_ptr = self.data_ptr.add(layout.last_dt_offset) as *mut u32;
            *dt_ptr = (last_dt as f32).to_bits().to_le();

            // Write state vector (x)
            let x_ptr = self.data_ptr.add(layout.vector_offset) as *mut f32;
            for i in 0..dim {
                *x_ptr.add(i) = cell.x[i] as f32;
            }

            // Write packed lower-triangular covariance matrix P (D*(D+1)/2 elements)
            let p_ptr = self.data_ptr.add(layout.matrix_offset) as *mut f32;
            let mut idx = 0;
            for r in 0..dim {
                for c in 0..r {
                    let sym_val = 0.5 * (cell.p[(r, c)] + cell.p[(c, r)]);
                    *p_ptr.add(idx) = sym_val as f32;
                    idx += 1;
                }
                *p_ptr.add(idx) = cell.p[(r, r)] as f32;
                idx += 1;
            }
        }
    }
}
