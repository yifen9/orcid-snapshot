use crate::io::zstd;
use anyhow::{Context, Result, bail};
use arrow_array::types::{
    Float32Type, Float64Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, ListArray, PrimitiveArray, RecordBatch,
    StringArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use parquet::arrow::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub type Column = (Field, ArrayRef);

const BATCH: usize = 1 << 16;

pub struct Writer {
    path: PathBuf,
    temporary: PathBuf,
    inner: Option<(ArrowWriter<File>, SchemaRef)>,
    rows: u64,
}

impl Writer {
    pub fn new(path: &Path) -> Self {
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(".tmp");
        Self {
            path: path.to_path_buf(),
            temporary: path.with_file_name(name),
            inner: None,
            rows: 0,
        }
    }

    pub fn push(&mut self, columns: Vec<Column>) -> Result<()> {
        let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns.into_iter().unzip();
        if self.inner.is_none() {
            if let Some(parent) = self.path.parent() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            let schema = Arc::new(Schema::new(fields.clone()));
            let file = File::create(&self.temporary)
                .with_context(|| format!("creating {}", self.temporary.display()))?;
            let writer = ArrowWriter::try_new(file, schema.clone(), Some(zstd()))?;
            self.inner = Some((writer, schema));
        }
        let Some((writer, schema)) = self.inner.as_mut() else {
            bail!("{} is not open", self.path.display());
        };
        if schema.fields().iter().map(|f| f.as_ref()).ne(fields.iter()) {
            bail!(
                "{} received a batch with another schema",
                self.path.display()
            );
        }
        let batch = RecordBatch::try_new(schema.clone(), arrays)?;
        self.rows += batch.num_rows() as u64;
        writer.write(&batch)?;
        Ok(())
    }

    pub fn finish(self) -> Result<u64> {
        let Some((writer, _)) = self.inner else {
            bail!("{} received no batch", self.path.display());
        };
        let file = writer.into_inner()?;
        file.sync_all()
            .with_context(|| format!("syncing {}", self.temporary.display()))?;
        std::fs::rename(&self.temporary, &self.path)
            .with_context(|| format!("renaming to {}", self.path.display()))?;
        Ok(self.rows)
    }
}

pub fn write(path: &Path, columns: Vec<Column>) -> Result<u64> {
    let mut writer = Writer::new(path);
    writer.push(columns)?;
    writer.finish()
}

pub fn scan(
    path: &Path,
    columns: &[&str],
    mut each: impl FnMut(&RecordBatch) -> Result<()>,
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), columns.iter().copied());
    let reader = builder
        .with_projection(mask)
        .with_batch_size(BATCH)
        .build()?;
    for batch in reader {
        let batch = batch.with_context(|| format!("reading {}", path.display()))?;
        each(&batch).with_context(|| format!("in {}", path.display()))?;
    }
    Ok(())
}

pub fn parts(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "parquet") {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

pub fn values<'a, T: ArrowPrimitiveType>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a PrimitiveArray<T>> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column {name}"))?
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .with_context(|| format!("column {name} is not {}", T::DATA_TYPE))
}

pub fn texts<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column {name}"))?
        .as_any()
        .downcast_ref::<StringArray>()
        .with_context(|| format!("column {name} is not text"))
}

pub fn text_at(array: &StringArray, row: usize) -> Option<&str> {
    array.is_valid(row).then(|| array.value(row))
}

fn primitive<T: ArrowPrimitiveType>(name: &str, values: Vec<T::Native>) -> Column {
    (
        Field::new(name, T::DATA_TYPE, false),
        Arc::new(PrimitiveArray::<T>::from_iter_values(values)),
    )
}

fn nullable<T: ArrowPrimitiveType>(name: &str, values: Vec<Option<T::Native>>) -> Column {
    (
        Field::new(name, T::DATA_TYPE, true),
        Arc::new(PrimitiveArray::<T>::from_iter(values)),
    )
}

pub fn u8s(name: &str, values: Vec<u8>) -> Column {
    primitive::<UInt8Type>(name, values)
}

pub fn u16s(name: &str, values: Vec<u16>) -> Column {
    primitive::<UInt16Type>(name, values)
}

pub fn u32s(name: &str, values: Vec<u32>) -> Column {
    primitive::<UInt32Type>(name, values)
}

pub fn u64s(name: &str, values: Vec<u64>) -> Column {
    primitive::<UInt64Type>(name, values)
}

pub fn f64s(name: &str, values: Vec<f64>) -> Column {
    primitive::<Float64Type>(name, values)
}

pub fn f32s(name: &str, values: Vec<f32>) -> Column {
    primitive::<Float32Type>(name, values)
}

pub fn opt_u16s(name: &str, values: Vec<Option<u16>>) -> Column {
    nullable::<UInt16Type>(name, values)
}

pub fn opt_u64s(name: &str, values: Vec<Option<u64>>) -> Column {
    nullable::<UInt64Type>(name, values)
}

pub fn lists<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ListArray> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column {name}"))?
        .as_any()
        .downcast_ref::<ListArray>()
        .with_context(|| format!("column {name} is not a list"))
}

pub fn text_list(array: &ListArray, row: usize) -> Result<Vec<String>> {
    if array.is_null(row) {
        return Ok(Vec::new());
    }
    let inner = array.value(row);
    let strings = inner
        .as_any()
        .downcast_ref::<StringArray>()
        .context("list items are not text")?;
    Ok((0..strings.len())
        .filter(|&k| strings.is_valid(k))
        .map(|k| strings.value(k).to_owned())
        .collect())
}

pub fn opt_u8s(name: &str, values: Vec<Option<u8>>) -> Column {
    nullable::<UInt8Type>(name, values)
}

pub fn opt_u32s(name: &str, values: Vec<Option<u32>>) -> Column {
    nullable::<UInt32Type>(name, values)
}

pub fn opt_i32s(name: &str, values: Vec<Option<i32>>) -> Column {
    nullable::<Int32Type>(name, values)
}

pub fn opt_i64s(name: &str, values: Vec<Option<i64>>) -> Column {
    nullable::<Int64Type>(name, values)
}

pub fn opt_f64s(name: &str, values: Vec<Option<f64>>) -> Column {
    nullable::<Float64Type>(name, values)
}

pub fn flags(name: &str, values: Vec<bool>) -> Column {
    (
        Field::new(name, DataType::Boolean, false),
        Arc::new(BooleanArray::from(values)),
    )
}

pub fn opt_flags(name: &str, values: Vec<Option<bool>>) -> Column {
    (
        Field::new(name, DataType::Boolean, true),
        Arc::new(BooleanArray::from(values)),
    )
}

pub fn strs<S: AsRef<str>>(name: &str, values: impl IntoIterator<Item = S>) -> Column {
    (
        Field::new(name, DataType::Utf8, false),
        Arc::new(StringArray::from_iter_values(values)),
    )
}

pub fn opt_strs<S: AsRef<str>>(name: &str, values: impl IntoIterator<Item = Option<S>>) -> Column {
    (
        Field::new(name, DataType::Utf8, true),
        Arc::new(StringArray::from_iter(values)),
    )
}

pub fn str_lists(name: &str, lists: &[Vec<String>]) -> Column {
    let item = Arc::new(Field::new("item", DataType::Utf8, false));
    let mut offsets = vec![0i32];
    let mut values = Vec::new();
    for list in lists {
        values.extend(list.iter().map(String::as_str));
        offsets.push(values.len() as i32);
    }
    let array = ListArray::new(
        item.clone(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from_iter_values(values)),
        None,
    );
    (
        Field::new(name, DataType::List(item), false),
        Arc::new(array),
    )
}

pub fn opt_f32s(name: &str, values: Vec<Option<f32>>) -> Column {
    nullable::<Float32Type>(name, values)
}
