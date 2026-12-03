use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use geotiff_writer::{GeoTiffBuilder, StreamingTileWriter};
use ndarray::ArrayView2;

pub struct RawGeoTiff {
    pub path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub west_anchor: f64,
    pub top_anchor: f64,
    pub pixel_scale_x: f64,
    pub pixel_scale_y: f64,
    pub epsg_code: u32,
    pub nodata_val: f32,
    pub nodata_string: String,
    pub tile_width: usize,
    pub tile_height: usize,
    pub buffer: Vec<f32>,
    writer: Option<StreamingTileWriter<f32, BufWriter<File>>>,
}

pub const DEFAULT_TILE_SIZE: usize = 256;

impl RawGeoTiff {
    pub fn create<P: AsRef<Path>>(
        path: P,
        width: usize,
        height: usize,
        west_anchor: f64,
        top_anchor: f64,
        pixel_scale_x: f64,
        pixel_scale_y: f64,
        epsg_code: u32,
        nodata_val: f32,
    ) -> Result<Self, std::io::Error> {
        let path_buf = path.as_ref().to_path_buf();
        let nodata_string = nodata_val.to_string();
        let tile_width = DEFAULT_TILE_SIZE;
        let tile_height = DEFAULT_TILE_SIZE;

        let _ = std::fs::remove_file(&path_buf);

        let writer = GeoTiffBuilder::new(width as u32, height as u32)
            .epsg(epsg_code as u16)
            .origin(west_anchor, top_anchor)
            .pixel_scale(pixel_scale_x, pixel_scale_y)
            .nodata(&nodata_string)
            .tile_size(tile_width as u32, tile_height as u32)
            .tile_writer_file::<f32, _>(&path_buf)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

        Ok(Self {
            path: path_buf,
            width,
            height,
            west_anchor,
            top_anchor,
            pixel_scale_x,
            pixel_scale_y,
            epsg_code,
            nodata_val,
            nodata_string,
            tile_width,
            tile_height,
            buffer: vec![nodata_val; tile_width * tile_height],
            writer: Some(writer),
        })
    }

    // Resets the active tile region (`active_h * active_w`) to `nodata_val`.
    #[inline]
    pub fn reset_tile(&mut self, active_w: usize, active_h: usize) {
        self.buffer[..(active_w * active_h)].fill(self.nodata_val);
    }

    // Streams the completed `(active_h, active_w)` tile at `(x_off, y_off)` to disk.
    pub fn write_tile(&mut self, x_off: usize, y_off: usize, active_w: usize, active_h: usize) -> Result<(), std::io::Error> {
        if let Some(ref mut writer) = self.writer {
            let view = ArrayView2::from_shape((active_h, active_w), &self.buffer[..(active_w * active_h)])
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
            writer
                .write_tile(x_off, y_off, &view)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        }
        Ok(())
    }

    // Finalizes IFD headers and closes the tiled GeoTIFF file.
    pub fn flush(mut self) -> Result<(), std::io::Error> {
        if let Some(writer) = self.writer.take() {
            writer
                .finish()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        }
        Ok(())
    }
}

pub(crate) struct ConcurrentRasterBandWriter<'a> {
    layer_ptrs: Vec<*mut f32>,
    tile_w: usize,
    tile_h: usize,
    _marker: std::marker::PhantomData<&'a mut [f32]>,
}

unsafe impl Send for ConcurrentRasterBandWriter<'_> {}
unsafe impl Sync for ConcurrentRasterBandWriter<'_> {}

impl<'a> ConcurrentRasterBandWriter<'a> {
    // Sized to the active tile (`tile_w * tile_h`) instead of full grid.
    pub fn new(tifs: &'a mut [RawGeoTiff], tile_w: usize, tile_h: usize) -> Self {
        let expected_cells = tile_w * tile_h;
        let layer_ptrs = tifs
            .iter_mut()
            .map(|tif| {
                assert!(tif.buffer.len() >= expected_cells, "RawGeoTiff tile buffer too small");
                tif.buffer.as_mut_ptr()
            })
            .collect();

        Self {
            layer_ptrs,
            tile_w,
            tile_h,
            _marker: std::marker::PhantomData,
        }
    }

    // Returns a mutable row slice of length `tile_w` for `local_y` within the tile.
    #[inline(always)]
    pub unsafe fn row_slice_mut(&self, layer_idx: usize, local_y: usize) -> &mut [f32] {
        debug_assert!(local_y < self.tile_h && layer_idx < self.layer_ptrs.len());
        unsafe {
            let row_ptr = self.layer_ptrs[layer_idx].add(local_y * self.tile_w);
            std::slice::from_raw_parts_mut(row_ptr, self.tile_w)
        }
    }
}
