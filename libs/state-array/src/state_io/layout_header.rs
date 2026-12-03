use std::fs::File;
use std::io::{Read, Write, Seek, SeekFrom};
use std::path::Path;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

use crate::state_io::StorageError;

use lightweight_statemodel::system_models::{KinematicSurfaceSchema, TimeScale};
use lightweight_statemodel::telemetry::{TelemetryRecord};

/// Strict maximum binary sector boundary allocation envelope for database headers.
pub const HEADER_BLOCK_SIZE_BYTES: usize = 1024;

/// Byte footprint consumed by the metadata variables before the padding pool.
pub const METADATA_VARIABLE_FOOTPRINT_BYTES: usize = 120;

pub const HEADER_PADDING_POOL_SIZE: usize = HEADER_BLOCK_SIZE_BYTES - METADATA_VARIABLE_FOOTPRINT_BYTES;

pub const STATE_ARRAY_EXTENSION: &str = "lsma";
pub const TELEMETRY_ARRAY_EXTENSION: &str = "ltma";

pub const STATE_ARRAY_MAGIC: [u8; 4] = *b"LSMA";
pub const TELEMETRY_ARRAY_MAGIC: [u8; 4] = *b"LTMA";

macro_rules! define_header {
    ($($field:ident : $t:ty),* $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq)]
        #[repr(C)]
        pub struct ArrayLayoutHeader {
            pub magic_bytes: [u8; 4],
            pub file_version: u32,
            // Sequential variables block
            $(pub $field: $t,)*

            pub _trailing_alignment_pad: [u8; 6], // Pads variables segment block up to a multiple of 8
            pub padding_pool: [u8; HEADER_PADDING_POOL_SIZE], // Auto scales out to fill 1024 bytes
        }

        impl ArrayLayoutHeader {
            pub fn write_to_file(&self, file: &mut File) -> Result<(), std::io::Error> {
                file.seek(SeekFrom::Start(0))?;
                let mut buffer = [0u8; HEADER_BLOCK_SIZE_BYTES];
                self.write_to_slice(&mut buffer);
                file.write_all(&buffer)?;
                Ok(())
            }

            fn parse_bytes_from_file(file: &mut File) -> Result<Self, StorageError> {
                file.seek(SeekFrom::Start(0))?;
                let mut buffer = [0u8; HEADER_BLOCK_SIZE_BYTES];
                file.read_exact(&mut buffer)?;
                
                let mut magic_bytes = [0u8; 4];
                magic_bytes.copy_from_slice(&buffer[0..4]);
                
                if magic_bytes != STATE_ARRAY_MAGIC && magic_bytes != TELEMETRY_ARRAY_MAGIC {
                    return Err(StorageError::InvalidMagicSignature { 
                        expected_any: [STATE_ARRAY_MAGIC, TELEMETRY_ARRAY_MAGIC], 
                        found: magic_bytes 
                    });
                }

                let file_version = u32::from_le_bytes(buffer[4..8].try_into().unwrap());
                let mut offset = 8;

                $(
                    let size = std::mem::size_of::<$t>();
                    let $field = <$t>::from_le_bytes(buffer[offset..offset + size].try_into().unwrap());
                    offset += size;
                )*

                let mut _trailing_alignment_pad = [0u8; 6];
                _trailing_alignment_pad.copy_from_slice(&buffer[offset..offset + 6]);

                Ok(Self {
                    magic_bytes,
                    file_version,
                    $($field,)*
                    _trailing_alignment_pad,
                    padding_pool: [0u8; HEADER_PADDING_POOL_SIZE],
                })
            }

            pub fn write_to_slice(&self, dst: &mut [u8]) {
                debug_assert!(dst.len() >= HEADER_BLOCK_SIZE_BYTES);
                dst[..HEADER_BLOCK_SIZE_BYTES].fill(0);

                dst[0..4].copy_from_slice(&self.magic_bytes);
                dst[4..8].copy_from_slice(&self.file_version.to_le_bytes());
                let mut offset = 8;

                $(
                    let bytes = self.$field.to_le_bytes();
                    dst[offset..offset + bytes.len()].copy_from_slice(&bytes);
                    offset += bytes.len();
                )*

                dst[offset..offset + 6].copy_from_slice(&self._trailing_alignment_pad);
            }

        }
    };
}

define_header! {
    grid_width: u64,
    grid_height: u64,
    polynomial_order: u64,
    kinematic_order: u64,
    state_dimension: u64,
    telemetry_bytes: u64,
    state_array_id: u64,
    last_survey_timestamp: i64, 
    spatial_resolution_x: f64,
    spatial_resolution_y: f64,
    left_anchor: f64, 
    top_anchor: f64,  
    epsg_code: u32,
    init_p_diag: f32,
    translation_flag: u8,
    time_scale_code: u8
}

impl ArrayLayoutHeader {
    pub fn new(
        grid_width: u64, grid_height: u64, polynomial_order: u64, kinematic_order: u64,
        state_dimension: u64, last_survey_timestamp: i64, 
        spatial_resolution_x: f64, spatial_resolution_y: f64, left_anchor: f64, top_anchor: f64,
        epsg_code: u32, translation_flag: u8, time_scale_code: u8, 
        init_p_diag: f32, is_telemetry_file: bool,
    ) -> Self {
        let magic_bytes = if is_telemetry_file { TELEMETRY_ARRAY_MAGIC } else { STATE_ARRAY_MAGIC };
        
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        let state_array_id = hasher.finish();

        Self {
            magic_bytes,
            file_version: 1,
            grid_width, grid_height, polynomial_order, kinematic_order, state_dimension, 
            telemetry_bytes: TelemetryRecord::UNALIGNED_STRIDE_BYTES as u64, state_array_id,
            last_survey_timestamp, spatial_resolution_x, spatial_resolution_y,
            left_anchor, top_anchor, epsg_code, init_p_diag, translation_flag,
            time_scale_code,
            _trailing_alignment_pad: [0u8; 6],
            padding_pool: [0u8; HEADER_PADDING_POOL_SIZE],
        }
    }

    pub fn is_telemetry(&self) -> bool {
        self.magic_bytes == TELEMETRY_ARRAY_MAGIC
    }

    pub fn open_from_path<P: AsRef<Path>>(path: P, expect_telemetry: bool) -> Result<(Self, File), StorageError> {
        let path_ref = path.as_ref();
        
        if let Some(ext) = path_ref.extension().and_then(|e| e.to_str()) {
            let expected_ext = if expect_telemetry { TELEMETRY_ARRAY_EXTENSION } else { STATE_ARRAY_EXTENSION };
            if ext != expected_ext {
                return Err(StorageError::ExtensionMismatch { 
                    expected: expected_ext.to_string(), 
                    found: ext.to_string() 
                });
            }
        }

        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path_ref)
            .map_err(StorageError::IoError)?;

        let header = Self::parse_bytes_from_file(&mut file)?;
        
        if expect_telemetry && !header.is_telemetry() {
            return Err(StorageError::TelemetryExpectationMismatch);
        }
        if !expect_telemetry && header.is_telemetry() {
            return Err(StorageError::TelemetryExpectationMismatch);
        }

        Ok((header, file))
    }

    #[inline]
    pub fn extract_order_blueprint(&self) -> KinematicSurfaceSchema {
        KinematicSurfaceSchema {
            polynomial_order: self.polynomial_order as usize,
            kinematic_order: self.kinematic_order as usize,
            translation: self.translation_flag == 1,
            time_scale: TimeScale::from_time_scale_code(self.time_scale_code),
        }
    }

    // 16-byte aligned metadata header [timestamp(8) | counter(4) | pad(4)] + [x | P]
    pub fn calculate_cell_stride_bytes(&self) -> usize {
        let raw_stride = if self.is_telemetry() {
            self.telemetry_bytes as usize
        } else {
            let dim = self.state_dimension as usize;
            let packed_cov = (dim * (dim + 1)) / 2;
            16 + (dim + packed_cov) * 4
        };
        
        // Round raw footprints cleanly up to the nearest multiple of 8 bytes
        (raw_stride + 7) & !7
    }

    pub fn calculate_state_data_offset(&self, record_index: usize) -> usize {
        HEADER_BLOCK_SIZE_BYTES + (record_index * self.calculate_cell_stride_bytes())
    }

    #[inline]
    pub fn resolve_stride_layout(&self, record_index: usize) -> StateCellStrideLayout {
        let base_offset = self.calculate_state_data_offset(record_index);
        let dim = self.state_dimension as usize;
        
        let counter_offset = base_offset;            // Bytes 0..4  (u32)
        let last_dt_offset = base_offset + 4;        // Bytes 4..8  (f32)
        let timestamp_offset = base_offset + 8;      // Bytes 8..16 (i64)
        let vector_offset = base_offset + 16;        // Bytes 16..  (f32)
        let vector_bytes_len = dim * 4;
        
        let packed_cov_len = (dim * (dim + 1)) / 2;
        let matrix_offset = vector_offset + vector_bytes_len;
        let matrix_bytes_len = packed_cov_len * 4;
        
        StateCellStrideLayout {
            base_offset,
            counter_offset,
            last_dt_offset,
            timestamp_offset,
            vector_offset,
            vector_bytes_len,
            matrix_offset,
            matrix_bytes_len,
        }
    }

    #[inline(always)]
    pub fn total_cells(&self) -> usize {
        (self.grid_width as usize) * (self.grid_height as usize)
    }

    #[inline(always)]
    pub fn coord_to_index(&self, x: usize, y: usize) -> usize {
        (y * self.grid_width as usize) + x
    }

    #[inline(always)]
    pub fn index_to_coord(&self, record_index: usize) -> (usize, usize) {
        let w = self.grid_width as usize;
        (record_index % w, record_index / w)
    }

    #[inline(always)]
    pub fn row_major_indices(&self) -> std::ops::Range<usize> {
        0..self.total_cells()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCellStrideLayout {
    pub base_offset: usize,
    pub timestamp_offset: usize,
    pub counter_offset: usize,
    pub last_dt_offset: usize,
    pub vector_offset: usize,
    pub vector_bytes_len: usize,
    pub matrix_offset: usize,
    pub matrix_bytes_len: usize,
}
