pub mod layout_header;
pub mod state_mmap;
pub mod telemetry_mmap;
pub mod file_space;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum StorageError {
    #[error("I/O file error encountered while processing state array: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Header mismatch: Loaded file state dimension ({recorded}) does not match your runtime configuration ({requested})")]
    DimensionMismatch { recorded: u64, requested: u64 },

    #[error("File extension verification failed: Expected extension '.{expected}', but found '.{found}'")]
    ExtensionMismatch { expected: String, found: String },

    #[error("Invalid binary magic signature marker: Found {found:?}. File is either corrupted or not a valid project array cache.")]
    InvalidMagicSignature { expected_any: [[u8; 4]; 2], found: [u8; 4] },

    #[error("Semantic routing error: Intended to open file context, but parsed a mismatching dataset layout type flag.")]
    TelemetryExpectationMismatch,

    #[error("Dataset pairing mismatch: State file ID ({state_id:#018x}) does not match telemetry sidecar ID ({telemetry_id:#018x})")]
    DatasetIdMismatch { state_id: u64, telemetry_id: u64 },
}
