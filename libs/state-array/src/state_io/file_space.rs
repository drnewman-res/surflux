use std::path::{Path, PathBuf};
use std::fs::create_dir_all;
use crate::state_io::layout_header::{ArrayLayoutHeader, STATE_ARRAY_EXTENSION, TELEMETRY_ARRAY_EXTENSION};
use crate::state_io::state_mmap::MemoryMappedStateArray;
use crate::state_io::telemetry_mmap::MemoryMappedTelemetryArray;
use super::StorageError;

/// State File Space
/// The file layout manager for the dataset. Coordinates file paths and extension swapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateFileSpace {
    /// The primary absolute or relative path to the state database file (.lsma)
    pub state_path: PathBuf,
}

impl StateFileSpace {
    /// Instantiates a new file space representation from a base state file path.
    pub fn new<P: AsRef<Path>>(state_path: P) -> Self {
        Self {
            state_path: state_path.as_ref().to_path_buf(),
        }
    }

    pub fn verify_header_pairing(
        state_header: &ArrayLayoutHeader,
        telemetry_header: &ArrayLayoutHeader,
    ) -> Result<(), StorageError> {
        if state_header.state_array_id != telemetry_header.state_array_id {
            return Err(StorageError::DatasetIdMismatch {
                state_id: state_header.state_array_id,
                telemetry_id: telemetry_header.state_array_id,
            });
        }
        if state_header.grid_width != telemetry_header.grid_width
            || state_header.grid_height != telemetry_header.grid_height
        {
            return Err(StorageError::DimensionMismatch {
                recorded: state_header.grid_width,
                requested: telemetry_header.grid_width,
            });
        }
        Ok(())
    }

    /// Opens both the primary state array and its telemetry sidecar, enforcing pairing integrity.
    pub fn open(
        &self,
    ) -> Result<(MemoryMappedStateArray, MemoryMappedTelemetryArray), StorageError> {
        let state_db = MemoryMappedStateArray::open_existing(&self.state_path)?;
        let telemetry_db = MemoryMappedTelemetryArray::open_existing(self.telemetry_path())?;

        Self::verify_header_pairing(&state_db.header, &telemetry_db.header)?;

        Ok((state_db, telemetry_db))
    }

    /// Derives the twin telemetry sidecar path (.ltma) from the active state path.
    #[inline]
    pub fn telemetry_path(&self) -> PathBuf {
        self.state_path.with_extension(TELEMETRY_ARRAY_EXTENSION)
    }

    /// Safely ensures that all parent directory paths exist on disk 
    /// before any library attempts to open or initialize files.
    pub fn ensure_directories_exist(&self) -> Result<(), std::io::Error> {
        if let Some(parent) = self.state_path.parent() {
            create_dir_all(parent)?;
        }
        Ok(())
    }

    /// Validates that the state file path matches the binary extension constraint.
    pub fn validate_state_extension(&self) -> Result<(), String> {
        if self.state_path.extension().and_then(|s| s.to_str()) != Some(STATE_ARRAY_EXTENSION) {
            return Err(format!(
                "Invalid file layout target. Path must terminate with '.{}'", 
                STATE_ARRAY_EXTENSION
            ));
        }
        Ok(())
    }

    /// Clones both the `.lsma` state blog and its paired `.ltma` telemetry sidecar
    /// to a new destination path, returning a coordinated `StateFileSpace` for the copy.
    /// If `target_state_path` matches `self.state_path`, returns a clone of `self` without copying.
    pub fn clone_to<P: AsRef<Path>>(&self, target_state_path: P) -> Result<Self, std::io::Error> {
        let target_space = Self::new(target_state_path);
        target_space
            .validate_state_extension()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;

        if target_space.state_path == self.state_path {
            return Ok(self.clone());
        }

        if !self.state_path.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Source state array does not exist: {:?}", self.state_path),
            ));
        }

        let src_telemetry = self.telemetry_path();
        if !src_telemetry.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Source telemetry sidecar does not exist: {:?}", src_telemetry),
            ));
        }

        target_space.ensure_directories_exist()?;

        std::fs::copy(&self.state_path, &target_space.state_path)?;
        std::fs::copy(&src_telemetry, target_space.telemetry_path())?;

        Ok(target_space)
    }

    /// Resolves the active working `StateFileSpace` for an update pass:
    /// - `None` -> updates `self` in-place.
    /// - `Some(path)` -> clones `self` to `path` first (unless identical) and returns the new space.
    pub fn resolve_update_space<P: AsRef<Path>>(
        &self,
        output_override: Option<P>,
    ) -> Result<Self, std::io::Error> {
        match output_override {
            Some(out_path) => self.clone_to(out_path),
            None => Ok(self.clone()),
        }
    }
}
