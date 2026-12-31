pub mod raster_window;
pub mod lidar_window;
pub mod vincenty;
pub mod insar_window;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum DataStorageError {
    #[error("Failed to parse data file: {0}")]
    ParserError(String),
    #[error("Dataset '{0}' is missing a valid EPSG Coordinate Reference System tag. Refusing to assume a default CRS.")]
    MissingCrsMetadata(String),
}