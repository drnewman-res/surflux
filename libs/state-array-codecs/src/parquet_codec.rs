use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use arrow::array::{Array, ArrayRef, Float32Array, UInt32Array, UInt16Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use parquet::file::metadata::KeyValue;
use parquet::file::reader::FileReader; 

use crate::{DataEncoder, GeneralExporter, InteropMetadata, GeneralImporter, CellMeta};
use lightweight_statemodel::state_models::LightweightStateModel;
use lightweight_statemodel::telemetry::{TelemetryRecord, TelemetryScalar};

enum TelemetryColBuffer {
    F32(Vec<f32>),
    U16(Vec<u16>),
}

impl TelemetryColBuffer {
    fn from_scalar_template(sample: TelemetryScalar, capacity: usize) -> Self {
        match sample {
            TelemetryScalar::F32(_) => Self::F32(Vec::with_capacity(capacity)),
            TelemetryScalar::U16(_) => Self::U16(Vec::with_capacity(capacity)),
        }
    }

    fn arrow_data_type(&self) -> DataType {
        match self {
            Self::F32(_) => DataType::Float32,
            Self::U16(_) => DataType::UInt16,
        }
    }

    fn push_scalar(&mut self, val: TelemetryScalar) {
        match (self, val) {
            (Self::F32(buf), TelemetryScalar::F32(v)) => buf.push(v),
            (Self::U16(buf), TelemetryScalar::U16(v)) => buf.push(v),
            _ => unreachable!("TelemetryScalar type mismatch in Parquet column buffer"),
        }
    }

    fn push_null_sentinel(&mut self) {
        match self {
            Self::F32(buf) => buf.push(f32::NAN),
            Self::U16(buf) => buf.push(0),
        }
    }

    fn take_arrow_array(&mut self, capacity: usize) -> ArrayRef {
        match self {
            Self::F32(buf) => {
                let taken = std::mem::replace(buf, Vec::with_capacity(capacity));
                Arc::new(Float32Array::from(taken)) as ArrayRef
            }
            Self::U16(buf) => {
                let taken = std::mem::replace(buf, Vec::with_capacity(capacity));
                Arc::new(UInt16Array::from(taken)) as ArrayRef
            }
        }
    }
}

pub struct ParquetStateExporter;

impl ParquetStateExporter {
    pub fn export_to_parquet<P: AsRef<Path>>(
        state_path: P,
        telemetry_path: P,
        parquet_path: P,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let encoder = ParquetEncoder::new(parquet_path, 64_000);
        GeneralExporter::run_export(state_path, telemetry_path, encoder)?;
        Ok(())
    }
}

pub struct ParquetEncoder {
    file_path: std::path::PathBuf,
    writer: Option<ArrowWriter<File>>,
    schema: Option<Arc<Schema>>,
    dim: usize,
    chunk_capacity: usize,

    grid_x: Vec<u32>,
    grid_y: Vec<u32>,
    timestamps: Vec<i64>,
    last_dts: Vec<f32>,
    update_counts: Vec<u32>,
    state_columns: Vec<Vec<f32>>,
    covariance_columns: Vec<Vec<f32>>,
    telemetry_columns: Vec<TelemetryColBuffer>,
}

impl ParquetEncoder {
    pub fn new<P: AsRef<Path>>(output_path: P, chunk_capacity: usize) -> Self {
        let template_scalars = TelemetryRecord::default().to_scalars();
        let telemetry_columns = template_scalars
            .iter()
            .map(|&s| TelemetryColBuffer::from_scalar_template(s, chunk_capacity))
            .collect();

        Self {
            file_path: output_path.as_ref().to_path_buf(),
            writer: None,
            schema: None,
            dim: 0,
            chunk_capacity,
            grid_x: Vec::with_capacity(chunk_capacity),
            grid_y: Vec::with_capacity(chunk_capacity),
            timestamps: Vec::with_capacity(chunk_capacity),
            last_dts: Vec::with_capacity(chunk_capacity),
            update_counts: Vec::with_capacity(chunk_capacity),
            state_columns: Vec::new(),
            covariance_columns: Vec::new(),
            telemetry_columns,
        }
    }

    fn flush_chunk(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if self.grid_x.is_empty() {
            return Ok(());
        }

        let writer = self.writer.as_mut().ok_or("Parquet writer uninitialized")?;
        let schema = self.schema.as_ref().ok_or("Arrow schema uninitialized")?;

        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(std::mem::take(&mut self.grid_x))) as ArrayRef,
            Arc::new(UInt32Array::from(std::mem::take(&mut self.grid_y))) as ArrayRef,
            Arc::new(Int64Array::from(std::mem::take(&mut self.timestamps))) as ArrayRef,
            Arc::new(Float32Array::from(std::mem::take(&mut self.last_dts))) as ArrayRef,
            Arc::new(UInt32Array::from(std::mem::take(&mut self.update_counts))) as ArrayRef,
        ];

        let old_state_cols = std::mem::replace(
            &mut self.state_columns,
            vec![Vec::with_capacity(self.chunk_capacity); self.dim],
        );
        for col in old_state_cols {
            arrays.push(Arc::new(Float32Array::from(col)) as ArrayRef);
        }

        let old_cov_cols = std::mem::replace(
            &mut self.covariance_columns,
            vec![Vec::with_capacity(self.chunk_capacity); self.dim * self.dim],
        );
        for col in old_cov_cols {
            arrays.push(Arc::new(Float32Array::from(col)) as ArrayRef);
        }

        for tel_col in &mut self.telemetry_columns {
            arrays.push(tel_col.take_arrow_array(self.chunk_capacity));
        }

        let batch = RecordBatch::try_new(schema.clone(), arrays)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;
        writer
            .write(&batch)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

        self.grid_x = Vec::with_capacity(self.chunk_capacity);
        self.grid_y = Vec::with_capacity(self.chunk_capacity);
        self.timestamps = Vec::with_capacity(self.chunk_capacity);
        self.last_dts = Vec::with_capacity(self.chunk_capacity);
        self.update_counts = Vec::with_capacity(self.chunk_capacity);

        Ok(())
    }
}

impl DataEncoder for ParquetEncoder {
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn write_header(&mut self, meta: &InteropMetadata) -> Result<(), Self::Error> {
        self.dim = meta.state_dimension as usize;

        let mut fields = vec![
            Field::new("grid_x", DataType::UInt32, false),
            Field::new("grid_y", DataType::UInt32, false),
            Field::new("timestamp", DataType::Int64, false),
            Field::new("last_dt", DataType::Float32, true),
            Field::new("update_count", DataType::UInt32, false),
        ];

        for i in 0..self.dim {
            fields.push(Field::new(format!("x_{}", i), DataType::Float32, true));
        }
        for r in 0..self.dim {
            for c in 0..self.dim {
                fields.push(Field::new(format!("P_{}_{}", r, c), DataType::Float32, true));
            }
        }

        for (name, col_buf) in TelemetryRecord::FIELD_NAMES.iter().zip(self.telemetry_columns.iter()) {
            fields.push(Field::new(*name, col_buf.arrow_data_type(), true));
        }

        let schema = Arc::new(Schema::new(fields));
        self.schema = Some(schema.clone());

        let mut kv_meta = std::collections::HashMap::new();
        kv_meta.insert("interop_header_json".to_string(), serde_json::to_string(meta)?);

        let parquet_kv_vec: Vec<KeyValue> = kv_meta
            .into_iter()
            .map(|(k, v)| KeyValue::new(k, v))
            .collect();

        let props = WriterProperties::builder()
            .set_compression(parquet::basic::Compression::SNAPPY)
            .set_key_value_metadata(Some(parquet_kv_vec))
            .build();

        let file = File::create(&self.file_path)?;
        self.writer = Some(
            ArrowWriter::try_new(file, schema, Some(props))
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?,
        );

        self.state_columns = vec![Vec::with_capacity(self.chunk_capacity); self.dim];
        self.covariance_columns = vec![Vec::with_capacity(self.chunk_capacity); self.dim * self.dim];

        Ok(())
    }

    fn encode_cell(
        &mut self,
        x: u32,
        y: u32,
        cell_meta: Option<CellMeta>,
        state: Option<&LightweightStateModel>,
        telemetry: Option<&TelemetryRecord>,
    ) -> Result<(), Self::Error> {
        self.grid_x.push(x);
        self.grid_y.push(y);

        match cell_meta {
            Some(cm) => {
                self.timestamps.push(cm.timestamp);
                self.last_dts.push(cm.last_dt);
                self.update_counts.push(cm.update_count);
            }
            None => {
                self.timestamps.push(0);
                self.last_dts.push(f32::NAN);
                self.update_counts.push(0);
            }
        }

        match state {
            Some(model) => {
                for i in 0..self.dim {
                    self.state_columns[i].push(model.x[i] as f32);
                }
                let matrix_slice = model.p.as_slice();
                for (idx, &val) in matrix_slice.iter().enumerate() {
                    self.covariance_columns[idx].push(val as f32);
                }
            }
            None => {
                for i in 0..self.dim {
                    self.state_columns[i].push(f32::NAN);
                }
                for i in 0..self.covariance_columns.len() {
                    self.covariance_columns[i].push(f32::NAN);
                }
            }
        }

        match telemetry {
            Some(t) => {
                for (col_buf, scalar) in self.telemetry_columns.iter_mut().zip(t.to_scalars()) {
                    col_buf.push_scalar(scalar);
                }
            }
            None => {
                for col_buf in &mut self.telemetry_columns {
                    col_buf.push_null_sentinel();
                }
            }
        }

        if self.grid_x.len() >= self.chunk_capacity {
            self.flush_chunk()?;
        }

        Ok(())
    }

    fn finalize(mut self) -> Result<(), Self::Error> {
        self.flush_chunk()?;
        if let Some(writer) = self.writer.take() {
            writer
                .close()
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;
        }
        Ok(())
    }
}

impl ParquetStateExporter {
    pub fn import_from_parquet<P: AsRef<Path>>(
        state_path: P,
        telemetry_path: P,
        parquet_path: P,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let decoder = ParquetDecoder::new(parquet_path);
        GeneralImporter::run_import(state_path, telemetry_path, decoder)?;
        Ok(())
    }
}

pub struct ParquetDecoder {
    file_path: std::path::PathBuf,
}

impl ParquetDecoder {
    pub fn new<P: AsRef<Path>>(file_path: P) -> Self {
        Self { file_path: file_path.as_ref().to_path_buf() }
    }
}

impl crate::DataDecoder for ParquetDecoder {
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn read_header(&mut self) -> Result<InteropMetadata, Self::Error> {
        let file = File::open(&self.file_path)?;
        let reader = parquet::file::reader::SerializedFileReader::new(file)?;
        
        let full_metadata = reader.metadata();
        let file_metadata = full_metadata.file_metadata();
        let binding = file_metadata.key_value_metadata();
        let kv_meta = binding.as_ref().ok_or("Parquet custom key-value block missing entirely from file structure.")?;

        let encoded_string = kv_meta.iter()
            .find(|kv| kv.key == "interop_header_json")
            .and_then(|kv| kv.value.as_ref())
            .ok_or("Failed to locate 'interop_header_json' token inside Parquet footer blocks.")?;

        let meta: InteropMetadata = serde_json::from_str(encoded_string)?;
        Ok(meta)
    }

    fn decode_cells<F>(&mut self, mut cell_callback: F) -> Result<(), Self::Error>
    where
        F: FnMut(u32, u32, Option<CellMeta>, Option<&[f32]>, Option<&[f32]>, Option<&TelemetryRecord>),
    {
        enum TelemetryColRef<'a> {
            F32(&'a Float32Array),
            U16(&'a UInt16Array),
            Missing(TelemetryScalar),
        }

        let file = File::open(&self.file_path)?;

        let meta_file = file.try_clone()?;
        let meta_reader = parquet::file::reader::SerializedFileReader::new(meta_file)?;
        let full_metadata = meta_reader.metadata();
        let header_meta = serde_json::from_str::<InteropMetadata>(
            full_metadata
                .file_metadata()
                .key_value_metadata()
                .as_ref()
                .unwrap()
                .iter()
                .find(|kv| kv.key == "interop_header_json")
                .unwrap()
                .value
                .as_ref()
                .unwrap(),
        )?;
        let dim = header_meta.state_dimension as usize;

        let arrow_reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?
            .build()?;

        let mut s_buf = vec![0.0f32; dim];
        let mut p_buf = vec![0.0f32; dim * dim];
        let default_scalars = TelemetryRecord::default().to_scalars();
        let mut scalar_scratch = default_scalars;

        for batch_res in arrow_reader {
            let batch = batch_res?;
            let batch_schema = batch.schema();

            let col_x = batch.column(batch_schema.index_of("grid_x")?).as_any().downcast_ref::<UInt32Array>().unwrap();
            let col_y = batch.column(batch_schema.index_of("grid_y")?).as_any().downcast_ref::<UInt32Array>().unwrap();

            let col_ts = batch_schema.index_of("timestamp").ok()
                .and_then(|i| batch.column(i).as_any().downcast_ref::<Int64Array>());
            let col_dt = batch_schema.index_of("last_dt").ok()
                .and_then(|i| batch.column(i).as_any().downcast_ref::<Float32Array>());
            let col_cnt = batch_schema.index_of("update_count").ok()
                .and_then(|i| batch.column(i).as_any().downcast_ref::<UInt32Array>());

            let x0_idx = batch_schema.index_of("x_0")?;
            let mut state_cols = Vec::with_capacity(dim);
            for i in 0..dim {
                state_cols.push(batch.column(x0_idx + i).as_any().downcast_ref::<Float32Array>().unwrap());
            }

            let mut cov_cols = Vec::with_capacity(dim * dim);
            for i in 0..(dim * dim) {
                cov_cols.push(batch.column(x0_idx + dim + i).as_any().downcast_ref::<Float32Array>().unwrap());
            }

            let tel_col_refs: Vec<TelemetryColRef> = TelemetryRecord::FIELD_NAMES
                .iter()
                .zip(default_scalars.iter())
                .map(|(&name, &default_val)| match batch_schema.index_of(name) {
                    Ok(idx) => {
                        let col = batch.column(idx);
                        if let Some(arr) = col.as_any().downcast_ref::<Float32Array>() {
                            TelemetryColRef::F32(arr)
                        } else if let Some(arr) = col.as_any().downcast_ref::<UInt16Array>() {
                            TelemetryColRef::U16(arr)
                        } else {
                            TelemetryColRef::Missing(default_val)
                        }
                    }
                    Err(_) => TelemetryColRef::Missing(default_val),
                })
                .collect();

            for row_idx in 0..batch.num_rows() {
                let x = col_x.value(row_idx);
                let y = col_y.value(row_idx);

                if state_cols[0].value(row_idx).is_nan() {
                    cell_callback(x, y, None, None, None, None);
                } else {
                    for i in 0..dim {
                        s_buf[i] = state_cols[i].value(row_idx);
                    }
                    for i in 0..(dim * dim) {
                        p_buf[i] = cov_cols[i].value(row_idx);
                    }

                    let c_meta = CellMeta {
                        timestamp: col_ts.map(|c| c.value(row_idx)).unwrap_or(header_meta.last_survey_timestamp),
                        last_dt: col_dt.and_then(|c| (!c.is_null(row_idx)).then(|| c.value(row_idx))).unwrap_or(0.0),
                        update_count: col_cnt.map(|c| c.value(row_idx)).unwrap_or(1),
                    };

                    for (slot, col_ref) in tel_col_refs.iter().enumerate() {
                        scalar_scratch[slot] = match *col_ref {
                            TelemetryColRef::F32(arr) => {
                                if arr.is_null(row_idx) {
                                    default_scalars[slot]
                                } else {
                                    TelemetryScalar::F32(arr.value(row_idx))
                                }
                            }
                            TelemetryColRef::U16(arr) => {
                                if arr.is_null(row_idx) {
                                    default_scalars[slot]
                                } else {
                                    TelemetryScalar::U16(arr.value(row_idx))
                                }
                            }
                            TelemetryColRef::Missing(def) => def,
                        };
                    }

                    let telemetry_record = TelemetryRecord::from_scalars(&scalar_scratch);
                    cell_callback(x, y, Some(c_meta), Some(&s_buf), Some(&p_buf), Some(&telemetry_record));
                }
            }
        }

        Ok(())
    }
}
