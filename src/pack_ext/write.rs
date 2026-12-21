use anyhow::{Context, Result, bail};
use arrow_array::{RecordBatch, RecordBatchReader, UInt32Array};
use arrow_ipc::CompressionType;
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::{IpcWriteOptions, StreamWriter};
use arrow_schema::{Schema, SchemaRef};
use arrow_select::concat::concat_batches;
use arrow_select::take::take_record_batch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::{
    ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory, ArrowWriterOptions,
    compute_leaves,
};
use parquet::arrow::{ArrowSchemaConverter, ArrowWriter};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const ROW_GROUP: usize = 1 << 24;
pub const PAGE: usize = 1 << 26;
pub const READ_BATCH: usize = 1 << 16;
const BUFFER: usize = 1 << 20;
const SPILL_BUFFER: usize = 1 << 18;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enc {
    Dict,
    Plain,
    Bss,
    Delta,
    DeltaLen,
    DeltaBytes,
    Rle,
}

impl Enc {
    pub fn name(self) -> &'static str {
        match self {
            Enc::Dict => "RLE_DICTIONARY (fallback PLAIN)",
            Enc::Plain => "PLAIN",
            Enc::Bss => "BYTE_STREAM_SPLIT",
            Enc::Delta => "DELTA_BINARY_PACKED",
            Enc::DeltaLen => "DELTA_LENGTH_BYTE_ARRAY",
            Enc::DeltaBytes => "DELTA_BYTE_ARRAY",
            Enc::Rle => "RLE",
        }
    }

    fn parquet(self) -> Encoding {
        match self {
            Enc::Dict | Enc::Plain => Encoding::PLAIN,
            Enc::Bss => Encoding::BYTE_STREAM_SPLIT,
            Enc::Delta => Encoding::DELTA_BINARY_PACKED,
            Enc::DeltaLen => Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Enc::DeltaBytes => Encoding::DELTA_BYTE_ARRAY,
            Enc::Rle => Encoding::RLE,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Spec {
    pub name: String,
    pub enc: Enc,
    pub level: i32,
}

pub fn spec(name: &str, code: &str) -> Spec {
    let (e, l) = code.split_at(1);
    let enc = match e {
        "D" => Enc::Dict,
        "P" => Enc::Plain,
        "B" => Enc::Bss,
        "T" => Enc::Delta,
        "L" => Enc::DeltaLen,
        "A" => Enc::DeltaBytes,
        _ => Enc::Rle,
    };
    Spec {
        name: name.to_owned(),
        enc,
        level: l.parse().unwrap_or(19),
    }
}

pub fn properties(schema: &Schema, specs: &[Spec]) -> Result<WriterProperties> {
    let descr = ArrowSchemaConverter::new().convert(schema)?;
    let mut b = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .set_data_page_size_limit(PAGE)
        .set_dictionary_page_size_limit(PAGE)
        .set_data_page_row_count_limit(ROW_GROUP)
        .set_max_row_group_row_count(Some(ROW_GROUP))
        .set_dictionary_enabled(false)
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(19)?));
    for col in descr.columns() {
        let path = col.path().clone();
        let top = path.parts()[0].clone();
        let s = specs
            .iter()
            .find(|s| s.name == top)
            .with_context(|| format!("no encoding for column {top}"))?;
        b = b.set_column_compression(
            path.clone(),
            Compression::ZSTD(ZstdLevel::try_new(s.level)?),
        );
        b = if s.enc == Enc::Dict {
            b.set_column_dictionary_enabled(path, true)
        } else {
            b.set_column_dictionary_enabled(path.clone(), false)
                .set_column_encoding(path, s.enc.parquet())
        };
    }
    Ok(b.build())
}

type FileSink = SerializedFileWriter<BufWriter<File>>;

pub struct Sink {
    path: PathBuf,
    temporary: PathBuf,
    writer: FileSink,
    factory: ArrowRowGroupWriterFactory,
    schema: SchemaRef,
    leaves: Vec<(usize, usize)>,
    pending: Vec<RecordBatch>,
    pending_rows: usize,
    together: usize,
    index: usize,
    rows: u64,
}

fn leaf_map(schema: &Schema) -> Result<Vec<(usize, usize)>> {
    let descr = ArrowSchemaConverter::new().convert(schema)?;
    let mut out = Vec::new();
    let mut last: Option<(usize, usize)> = None;
    for col in descr.columns() {
        let top = schema.index_of(&col.path().parts()[0])?;
        let k = match last {
            Some((t, k)) if t == top => k + 1,
            _ => 0,
        };
        last = Some((top, k));
        out.push((top, k));
    }
    Ok(out)
}

impl Sink {
    pub fn create(path: &Path, schema: SchemaRef, specs: &[Spec], together: usize) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(".tmp");
        let temporary = path.with_file_name(name);
        let file = File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        let options = ArrowWriterOptions::new()
            .with_properties(properties(&schema, specs)?)
            .with_skip_arrow_metadata(true);
        let arrow = ArrowWriter::try_new_with_options(
            BufWriter::with_capacity(BUFFER, file),
            schema.clone(),
            options,
        )?;
        let (writer, factory) = arrow.into_serialized_writer()?;
        Ok(Self {
            path: path.to_path_buf(),
            temporary,
            writer,
            factory,
            leaves: leaf_map(&schema)?,
            schema,
            pending: Vec::new(),
            pending_rows: 0,
            together: together.max(1),
            index: 0,
            rows: 0,
        })
    }

    pub fn push(&mut self, batch: RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if batch.schema().fields() != self.schema.fields() {
            bail!(
                "{} received a batch with another schema",
                self.path.display()
            );
        }
        self.pending_rows += batch.num_rows();
        self.pending.push(batch);
        while self.pending_rows >= ROW_GROUP * self.together {
            let groups = (0..self.together).map(|_| self.cut(ROW_GROUP)).collect();
            self.encode(groups)?;
        }
        Ok(())
    }

    fn cut(&mut self, n: usize) -> Vec<RecordBatch> {
        let mut out = Vec::new();
        let mut need = n;
        while need > 0 && !self.pending.is_empty() {
            let b = self.pending.remove(0);
            if b.num_rows() <= need {
                need -= b.num_rows();
                out.push(b);
            } else {
                out.push(b.slice(0, need));
                self.pending.insert(0, b.slice(need, b.num_rows() - need));
                need = 0;
            }
        }
        let taken: usize = out.iter().map(RecordBatch::num_rows).sum();
        self.pending_rows -= taken;
        out
    }

    fn encode(&mut self, groups: Vec<Vec<RecordBatch>>) -> Result<()> {
        let mut tasks: Vec<(usize, usize, ArrowColumnWriter)> = Vec::new();
        for g in 0..groups.len() {
            let writers = self.factory.create_column_writers(self.index)?;
            self.index += 1;
            tasks.extend(writers.into_iter().enumerate().map(|(j, w)| (g, j, w)));
        }
        let schema = &self.schema;
        let leaves = &self.leaves;
        let groups_ref = &groups;
        let chunks: Vec<(usize, ArrowColumnChunk)> = tasks
            .into_par_iter()
            .map(|(g, j, mut w)| -> Result<(usize, ArrowColumnChunk)> {
                let (top, k) = leaves[j];
                let field = schema.field(top);
                for b in &groups_ref[g] {
                    let mut ls = compute_leaves(field, b.column(top))?;
                    w.write(&ls.swap_remove(k))?;
                }
                Ok((g, w.close()?))
            })
            .collect::<Result<_>>()?;
        let mut chunks = chunks.into_iter().peekable();
        for (g, group) in groups.iter().enumerate() {
            let mut rg = self.writer.next_row_group()?;
            while let Some((_, c)) = chunks.next_if(|(cg, _)| *cg == g) {
                c.append_to_row_group(&mut rg)?;
            }
            rg.close()?;
            self.rows += group.iter().map(|b| b.num_rows() as u64).sum::<u64>();
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(u64, u64)> {
        while self.pending_rows > 0 {
            let mut groups = Vec::new();
            while self.pending_rows > 0 && groups.len() < self.together {
                groups.push(self.cut(ROW_GROUP));
            }
            self.encode(groups)?;
        }
        let file = self
            .writer
            .into_inner()?
            .into_inner()
            .map_err(|e| e.into_error())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&self.temporary, &self.path)
            .with_context(|| format!("renaming to {}", self.path.display()))?;
        Ok((self.rows, std::fs::metadata(&self.path)?.len()))
    }
}

pub fn write_one(
    path: &Path,
    batch: RecordBatch,
    specs: &[Spec],
    together: usize,
) -> Result<(u64, u64)> {
    let mut sink = Sink::create(path, batch.schema(), specs, together)?;
    sink.push(batch)?;
    sink.finish()
}

pub struct Spill {
    path: PathBuf,
    writer: Mutex<Option<StreamWriter<BufWriter<File>>>>,
}

impl Spill {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            writer: Mutex::new(None),
        }
    }

    pub fn write(&self, batch: &RecordBatch) -> Result<()> {
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| anyhow::anyhow!("spill lock poisoned"))?;
        if guard.is_none() {
            if let Some(parent) = self.path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let file = File::create(&self.path)
                .with_context(|| format!("creating {}", self.path.display()))?;
            *guard = Some(StreamWriter::try_new_with_options(
                BufWriter::with_capacity(SPILL_BUFFER, file),
                &batch.schema(),
                IpcWriteOptions::default().try_with_compression(Some(CompressionType::ZSTD))?,
            )?);
        }
        if let Some(w) = guard.as_mut() {
            w.write(batch)?;
        }
        Ok(())
    }

    pub fn close(&self) -> Result<()> {
        let mut guard = self
            .writer
            .lock()
            .map_err(|_| anyhow::anyhow!("spill lock poisoned"))?;
        if let Some(mut w) = guard.take() {
            w.finish()?;
            w.into_inner()?.into_inner().map_err(|e| e.into_error())?;
        }
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub fn write_schema(path: &Path, schema: &Schema) -> Result<()> {
    crate::io::write_atomic(path, |w| {
        let mut s = StreamWriter::try_new(w, schema)?;
        s.finish()?;
        Ok(())
    })
}

pub fn read_schema(path: &Path) -> Result<SchemaRef> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(StreamReader::try_new(BufReader::new(file), None)?.schema())
}

pub fn rows_of(path: &Path) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = parquet::file::serialized_reader::SerializedFileReader::new(file)?;
    Ok(parquet::file::reader::FileReader::metadata(&reader)
        .file_metadata()
        .num_rows() as u64)
}

pub fn read_spill(path: &Path) -> Result<Option<RecordBatch>> {
    if !path.exists() {
        return Ok(None);
    }
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = StreamReader::try_new(BufReader::with_capacity(BUFFER, file), None)?;
    let schema = reader.schema();
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Some(concat_batches(&schema, &batches)?))
}

pub fn sorted_by_key(batch: &RecordBatch, key: &[(u64, u64)]) -> Result<RecordBatch> {
    let mut order: Vec<u32> = (0..key.len() as u32).collect();
    order.par_sort_unstable_by_key(|&i| key[i as usize]);
    Ok(take_record_batch(batch, &UInt32Array::from(order))?)
}

pub fn read_parquet(path: &Path, columns: Option<&[&str]>) -> Result<RecordBatch> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let builder = match columns {
        Some(cs) => {
            let mask = parquet::arrow::ProjectionMask::columns(
                builder.parquet_schema(),
                cs.iter().copied(),
            );
            builder.with_projection(mask)
        }
        None => builder,
    };
    let reader = builder.with_batch_size(READ_BATCH).build()?;
    let schema = reader.schema();
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(concat_batches(&schema, &batches)?)
}

pub fn parquet_batches(
    path: &Path,
) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(ParquetRecordBatchReaderBuilder::try_new(file)?
        .with_batch_size(READ_BATCH)
        .build()?)
}
