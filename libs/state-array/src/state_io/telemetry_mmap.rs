use std::path::Path;
use std::fs::OpenOptions;
use memmap2::MmapMut;
use crate::state_io::layout_header::{ArrayLayoutHeader, HEADER_BLOCK_SIZE_BYTES};
use lightweight_statemodel::telemetry::TelemetryRecord;
use super::StorageError;

pub struct MemoryMappedTelemetryArray {
    pub header: ArrayLayoutHeader,
    pub cell_stride_bytes: usize,
    pub mmap: MmapMut,
}

pub struct ConcurrentTelemetryWriter {
    data_ptr: *mut u8,
    header: ArrayLayoutHeader,
}

unsafe impl Send for ConcurrentTelemetryWriter {}
unsafe impl Sync for ConcurrentTelemetryWriter {}

impl MemoryMappedTelemetryArray {
    pub fn create_new<P: AsRef<Path>>(
        path: P,
        state_header: &ArrayLayoutHeader,
    ) -> Result<Self, StorageError> {
        let mut header = ArrayLayoutHeader::new(
            state_header.grid_width,
            state_header.grid_height,
            state_header.polynomial_order,
            state_header.kinematic_order,
            state_header.state_dimension,
            state_header.last_survey_timestamp,
            state_header.spatial_resolution_x,
            state_header.spatial_resolution_y,
            state_header.left_anchor,
            state_header.top_anchor,
            state_header.epsg_code,
            state_header.translation_flag,
            state_header.time_scale_code,
            state_header.init_p_diag,
            true
        );
        header.state_array_id = state_header.state_array_id;
        
        let cell_stride_bytes = header.calculate_cell_stride_bytes(); 
        
        debug_assert_eq!(cell_stride_bytes, TelemetryRecord::COMPILED_STRIDE_BYTES);

        let payload_bytes = header.total_cells() * cell_stride_bytes;
        let total_size = HEADER_BLOCK_SIZE_BYTES + payload_bytes;

        let existed = path.as_ref().exists();

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path.as_ref())
            .map_err(StorageError::IoError)?;
            
        file.set_len(total_size as u64).map_err(StorageError::IoError)?;
        header.write_to_file(&mut file).map_err(StorageError::IoError)?;

        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        if existed {
            mmap[HEADER_BLOCK_SIZE_BYTES..].fill(0);
        }

        Ok(Self { header, cell_stride_bytes, mmap })
    }

    pub fn open_existing<P: AsRef<Path>>(path: P) -> Result<Self, StorageError> {
        let (header, file) = ArrayLayoutHeader::open_from_path(path, true)?;
        
        if header.state_dimension == 0 {
            return Err(StorageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Fatal: Loaded telemetry database header specifies a metric tracking dimension of zero."
            )));
        }

        let mmap = unsafe { memmap2::MmapMut::map_mut(&file)? };
        let cell_stride_bytes = header.calculate_cell_stride_bytes();

        Ok(Self { header, cell_stride_bytes, mmap })
    }

    pub fn update_last_survey_timestamp(&mut self, timestamp: i64) {
        self.header.last_survey_timestamp = timestamp;
        self.header.write_to_slice(&mut self.mmap);
    }

    pub fn concurrent_writer(&self) -> ConcurrentTelemetryWriter {
        ConcurrentTelemetryWriter {
            data_ptr: self.mmap.as_ptr() as *mut u8,
            header: self.header,
        }
    }

    #[inline]
    pub fn read_cell_telemetry(&self, record_index: usize) -> TelemetryRecord {
        let base_offset = self.header.calculate_state_data_offset(record_index);
        let disk_unaligned_bytes = self.header.telemetry_bytes as usize;

        unsafe {
            TelemetryRecord::decode_from_historical_bytes(
                self.mmap.as_ptr(),
                base_offset,
                disk_unaligned_bytes,
            )
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.mmap
    }

    pub fn flush_to_disk(&self) -> Result<(), std::io::Error> {
        self.mmap.flush()
    }
}

impl ConcurrentTelemetryWriter {
    /// Concurrent Telemetry Record Writer
    pub fn write_cell_telemetry(&self, record_index: usize, record: TelemetryRecord) {
        let base_offset = self.header.calculate_state_data_offset(record_index);
        
        unsafe {
            let target_ptr = self.data_ptr.add(base_offset);
            let src_ptr = &record as *const TelemetryRecord as *const u8;
            
            std::ptr::copy_nonoverlapping(src_ptr, target_ptr, TelemetryRecord::UNALIGNED_STRIDE_BYTES);
            
            let padding_slack = TelemetryRecord::COMPILED_STRIDE_BYTES - TelemetryRecord::UNALIGNED_STRIDE_BYTES;
            if padding_slack > 0 {
                std::ptr::write_bytes(target_ptr.add(TelemetryRecord::UNALIGNED_STRIDE_BYTES), 0, padding_slack);
            }
        }
    }
}
