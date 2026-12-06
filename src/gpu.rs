//! Optional GPU compute backend (`--features gpu`) using `wgpu` in 100% safe Rust
//! (RFD0002).
//!
//! When a [`GpuAccelerator`] is attached to a [`crate::DatafoxEnvironment`], eligible
//! recursive strata whose working set exceeds the configured thresholds execute their
//! semi-naive fixpoint rounds on the GPU via WGSL compute shaders (`src/gpu.wgsl`) and
//! write the complete, deduplicated rows back into the stratum's dense [`Table`].
//! Every other stratum—or any stratum that does not fit device buffer limits—falls back
//! transparently to the CPU dense evaluator with bit-for-bit identical answers.

use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use wgpu::util::DeviceExt;

use crate::body::{SimpleAtom, Source};
use crate::compiled::{Aggregated, CompiledRule, Made, Projected, Stratum};
use crate::numbers::NUMBERED;
use crate::program::Aggregate;
use crate::table::{Positions, Rows, Stored, Table};
use crate::{Error, Result};

const WG_SIZE: u32 = 128;
const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;
const NO_ROW: u32 = u32::MAX;

/// Default minimum matrix words (`num_rows * stride_u32`) to offload a binary matrix
/// stratum to the GPU: 16,384 `u32` words (64 KiB).
const DEFAULT_MIN_MATRIX_WORDS: usize = 16_384;

/// Default minimum edges to offload a unary frontier stratum to the GPU: 500,000 edges.
///
/// Reuses `Stored`'s parallel payload-only CSR (`Grouped`) on cold runs and caches the
/// uploaded GPU CSR buffers across evaluations via a `Weak<Stored>` handle.
const DEFAULT_MIN_FRONTIER_EDGES: usize = 500_000;

/// Maximum number of cached GPU frontier CSRs retained per [`GpuAccelerator`].
const MAX_CACHED_FRONTIER_CSRS: usize = 8;

/// The most words of delta chunk bits a matrix row has (`MAX_CHUNK_WORDS` in the WGSL):
/// rows of up to `8 * 32 * WG_SIZE` words.
const MAX_CHUNK_WORDS: usize = 8;

/// A row's sparse delta length when it's read whole (`SPARSE_DENSE` in the WGSL).
const SPARSE_DENSE: u32 = u32::MAX;
/// Rows keep sparse deltas while at most one word in this many is nonzero
/// (`SPARSE_FRACTION` in the WGSL): the buffer holds that many of the matrix's words.
const SPARSE_FRACTION: usize = 8;
/// The most (word, bits) pairs a round's sparse deltas hold: 512 MiB of them.
const MAX_SPARSE_PAIRS: usize = 1 << 26;

/// Uploads at least this large (4 MiB) are copied into mapped GPU memory on every core.
const PARALLEL_UPLOAD_BYTES: usize = 4 << 20;
const UPLOAD_CHUNK_BYTES: usize = 1 << 20;

/// Reachability rounds per submit: the first batch, and the most a batch doubles to.
const MIN_REACH_BATCH: usize = 4;
const MAX_REACH_BATCH: usize = 32;

/// Maximum adaptive rounds packed into a single GPU command submission.
const MAX_BATCH_ROUNDS: usize = 8;

/// Maximum dense key range for GPU distinct-count aggregates (1 GiB of `u32` counts).
const MAX_COUNT_NODES: usize = 1 << 28;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuEdge {
    u: u32,
    v: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatrixParams {
    num_rows: u32,
    num_cols: u32,
    stride: u32,
    num_items: u32,
    num_chunks: u32,
    chunk_words: u32,
    sparse_capacity: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReachParams {
    frontier_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Reusable GPU compute device and precompiled pipelines for accelerating dense recursive
/// Datalog strata.
///
/// Opening the GPU adapter and compiling the WGSL compute shaders takes about 20 ms.
/// [`GpuAccelerator::new`] pays it up front; [`GpuAccelerator::start`] pays it on a
/// background thread, so it overlaps loading facts, and evaluation waits for it only when a
/// stratum first needs the GPU. Share one `Arc<GpuAccelerator>` via
/// [`crate::DatafoxEnvironmentBuilder::with_gpu`] across evaluations to pay it once.
pub struct GpuAccelerator {
    /// The device once it's open: `None` if opening it failed, so every stratum runs on
    /// the CPU.
    gpu: OnceLock<Option<Gpu>>,
    /// The thread still opening the device, for [`GpuAccelerator::start`].
    opening: Mutex<Option<JoinHandle<Result<Gpu>>>>,
    min_matrix_words: usize,
    min_frontier_edges: usize,
    frontier_cache: Mutex<Vec<CachedFrontierCsr>>,
    #[cfg(test)]
    dispatched_strata: AtomicUsize,
}

/// An open GPU device, its queue and the compiled compute pipelines.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_name: String,
    pipelines: Pipelines,
}

struct CachedFrontierCsr {
    stored: Weak<Stored>,
    swap: bool,
    num_nodes: usize,
    edge_count: usize,
    b_offsets: Arc<wgpu::Buffer>,
    b_neighbors: Arc<wgpu::Buffer>,
}

struct Pipelines {
    matrix_or_csr: wgpu::ComputePipeline,
    matrix_or_load: wgpu::ComputePipeline,
    matrix_or_store: wgpu::ComputePipeline,
    matrix_bilinear_csr: wgpu::ComputePipeline,
    matrix_commit_dirty: wgpu::ComputePipeline,
    refresh_changed_cols: wgpu::ComputePipeline,
    reach_step: wgpu::ComputePipeline,
    reach_prepare: wgpu::ComputePipeline,
    count_distinct_csr: wgpu::ComputePipeline,
}

impl std::fmt::Debug for GpuAccelerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuAccelerator")
            .field("device_name", &self.device_name())
            .field("min_matrix_words", &self.min_matrix_words)
            .field("min_frontier_edges", &self.min_frontier_edges)
            .finish_non_exhaustive()
    }
}

impl GpuAccelerator {
    /// Initializes the default high-performance GPU adapter and compiles compute pipelines.
    ///
    /// # Errors
    /// Returns [`Error::Gpu`] if no compatible GPU adapter is found or device creation fails.
    pub fn new() -> Result<Self> {
        let gpu = Gpu::open()?;
        Ok(Self::with_state(OnceLock::from(Some(gpu)), None))
    }

    /// Starts opening the default high-performance GPU adapter on a background thread and
    /// returns at once.
    ///
    /// Evaluation waits for the device only when a stratum is first large enough to run
    /// on the GPU. If no device can be opened, every stratum runs on the CPU instead.
    #[must_use]
    pub fn start() -> Self {
        let opening = std::thread::Builder::new()
            .name("datafox-gpu-open".into())
            .spawn(Gpu::open)
            .ok();
        Self::with_state(OnceLock::new(), opening)
    }

    fn with_state(gpu: OnceLock<Option<Gpu>>, opening: Option<JoinHandle<Result<Gpu>>>) -> Self {
        Self {
            gpu,
            opening: Mutex::new(opening),
            min_matrix_words: DEFAULT_MIN_MATRIX_WORDS,
            min_frontier_edges: DEFAULT_MIN_FRONTIER_EDGES,
            frontier_cache: Mutex::new(Vec::new()),
            #[cfg(test)]
            dispatched_strata: AtomicUsize::new(0),
        }
    }

    /// The open device, waiting for [`GpuAccelerator::start`]'s thread if it's still
    /// opening it; `None` if it couldn't be opened.
    fn gpu(&self) -> Option<&Gpu> {
        self.gpu
            .get_or_init(|| {
                let opening = self.opening.lock().ok()?.take()?;
                opening.join().ok()?.ok()
            })
            .as_ref()
    }
}

impl Gpu {
    fn open() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|err| Error::Gpu {
            message: format!("no compatible GPU adapter found: {err}"),
        })?;
        let device_name = adapter.get_info().name;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("datafox-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|err| Error::Gpu {
            message: format!("failed to create GPU device for `{device_name}`: {err}"),
        })?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datafox-gpu-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
        });

        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let pipelines = Pipelines {
            matrix_or_csr: make("matrix_or_csr"),
            matrix_or_load: make("matrix_or_load"),
            matrix_or_store: make("matrix_or_store"),
            matrix_bilinear_csr: make("matrix_bilinear_csr"),
            matrix_commit_dirty: make("matrix_commit_dirty"),
            refresh_changed_cols: make("refresh_changed_cols"),
            reach_step: make("reach_step"),
            reach_prepare: make("reach_prepare"),
            count_distinct_csr: make("count_distinct_csr"),
        };

        Ok(Self {
            device,
            queue,
            device_name,
            pipelines,
        })
    }
}

impl GpuAccelerator {
    #[cfg(test)]
    pub(crate) fn dispatched_strata(&self) -> usize {
        self.dispatched_strata.load(Ordering::Relaxed)
    }

    /// Returns the name of the active GPU adapter (for example, `"Apple M1 Ultra"`), waiting
    /// for it to open; empty if no adapter could be opened.
    pub fn device_name(&self) -> &str {
        self.gpu().map_or("", |gpu| gpu.device_name.as_str())
    }

    /// Overrides the minimum working-set thresholds for offloading strata to the GPU.
    ///
    /// Pass `(0, 0)` to offload every structurally eligible recursive stratum regardless of
    /// size (useful for testing or benchmarking small workloads).
    #[must_use]
    pub fn with_min_work(mut self, matrix_words: usize, frontier_edges: usize) -> Self {
        self.min_matrix_words = matrix_words;
        self.min_frontier_edges = frontier_edges;
        self
    }

    /// Attempts to evaluate a recursive `stratum` to fixpoint on the GPU after round 0's
    /// base seed tuples have been committed into `tables`.
    ///
    /// Returns `true` if the stratum was evaluated completely on the GPU (and its `Table`
    /// has been replaced with the complete deduplicated rows), or `false` if the CPU
    /// evaluator should run the stratum instead.
    pub(crate) fn try_run_stratum(
        &self,
        stratum: &Stratum,
        added: &[(usize, Range<usize>)],
        tables: &mut [Table],
        store_relation: &mut dyn FnMut(&str, usize) -> Option<Arc<Stored>>,
    ) -> bool {
        let [(_, head)] = stratum.relations.as_slice() else {
            return false;
        };
        let head = *head;
        let Some((_, seed_delta)) = added.iter().find(|(id, _)| *id == head) else {
            return false;
        };
        if seed_delta.is_empty() {
            return false;
        }
        let arity = tables[head].rows().arity();
        match arity {
            2 => self.try_run_matrix_stratum(
                stratum,
                head,
                seed_delta.clone(),
                tables,
                store_relation,
            ),
            1 => self.try_run_frontier_stratum(
                stratum,
                head,
                seed_delta.clone(),
                tables,
                store_relation,
            ),
            _ => false,
        }
    }

    fn try_run_matrix_stratum(
        &self,
        stratum: &Stratum,
        head: usize,
        seed_delta: Range<usize>,
        tables: &mut [Table],
        store_relation: &mut dyn FnMut(&str, usize) -> Option<Arc<Stored>>,
    ) -> bool {
        let Some(plan) = MatrixPlan::recognize(stratum, head) else {
            return false;
        };

        let (row_pos, col_pos) = {
            let Some(positions) = tables[head].column_positions() else {
                return false;
            };
            let [p0, p1] = positions.as_slice() else {
                return false;
            };
            if plan.transposed {
                ((*p1).clone(), (*p0).clone())
            } else {
                ((*p0).clone(), (*p1).clone())
            }
        };

        let num_rows = row_pos.len();
        let num_cols = col_pos.len();
        if num_rows == 0 || num_cols == 0 {
            return false;
        }
        let stride = num_cols.div_ceil(32);
        let Some(matrix_words) = num_rows.checked_mul(stride) else {
            return false;
        };
        if matrix_words < self.min_matrix_words {
            return false;
        }
        let Some(matrix_bytes) = matrix_words.checked_mul(4) else {
            return false;
        };

        let has_load = plan
            .rules
            .iter()
            .any(|rule| matches!(rule, MatrixRule::Load { .. }));
        let has_store = plan
            .rules
            .iter()
            .any(|rule| matches!(rule, MatrixRule::Store { .. }));
        let has_bilinear = plan
            .rules
            .iter()
            .any(|rule| matches!(rule, MatrixRule::Bilinear { .. }));

        // Build `col_to_row` when indirect rules (`Load` or `Store`) are present.
        let mut col_to_row = Vec::new();
        if has_load || has_store {
            col_to_row.reserve(num_cols);
            for col in 0..num_cols {
                let col_u32 = u32::try_from(col).ok();
                let Some(col_u32) = col_u32 else {
                    return false;
                };
                let number = col_pos.number(col_u32);
                let row = row_pos.position(number).unwrap_or(NO_ROW);
                // Soundness guard for `Store`: every column value that could be written as
                // a row by `H(r, a) :- E(p, q), H(p, r), H(q, a)` must fit `row_pos`.
                if has_store && row == NO_ROW {
                    return false;
                }
                col_to_row.push(row);
            }
        }

        // Resolve all edge relations up front and check row/column coverage soundness.
        let mut copy_csrs: Vec<DstCsr> = Vec::new();
        let mut load_edges: Vec<Vec<GpuEdge>> = Vec::new();
        let mut store_edges: Vec<Vec<GpuEdge>> = Vec::new();
        let mut bilinear_csrs: Vec<(DenseCsr, DenseCsr)> = Vec::new();
        for rule in &plan.rules {
            match rule {
                MatrixRule::Copy { source, swap }
                | MatrixRule::Load { source, swap }
                | MatrixRule::Store { source, swap } => {
                    let stored = match source {
                        EdgeSource::Store(predicate) => store_relation(predicate, 2),
                        EdgeSource::Derived(_) => None,
                    };
                    let rows_ref = match (source, stored.as_deref()) {
                        (EdgeSource::Store(_), Some(s)) => s.rows(),
                        (EdgeSource::Store(_), None) => continue,
                        (EdgeSource::Derived(id), _) => tables[*id].rows(),
                    };
                    if rows_ref.is_empty() {
                        continue;
                    }
                    match rule {
                        MatrixRule::Copy { .. } => {
                            let Some(edges) = map_directed_edges(rows_ref, *swap, &row_pos, true)
                            else {
                                return false;
                            };
                            if !edges.is_empty() {
                                copy_csrs.push(DstCsr::build(&edges, num_rows));
                            }
                        }
                        MatrixRule::Load { .. } => {
                            let Some(edges) = map_directed_edges(rows_ref, *swap, &row_pos, true)
                            else {
                                return false;
                            };
                            if !edges.is_empty() {
                                load_edges.push(edges);
                            }
                        }
                        MatrixRule::Store { .. } => {
                            // For `Store`, both endpoints of `E(p, q)` are read as rows of `H`:
                            // an edge whose `p` or `q` isn't in `row_pos` can never match `H`.
                            let Some(edges) = map_directed_edges(rows_ref, *swap, &row_pos, false)
                            else {
                                return false;
                            };
                            if !edges.is_empty() {
                                store_edges.push(edges);
                            }
                        }
                        MatrixRule::Bilinear { .. } => unreachable!(),
                    }
                }
                MatrixRule::Bilinear {
                    left_source,
                    left_swap,
                    right_source,
                    right_swap,
                } => {
                    let left_stored = match left_source {
                        EdgeSource::Store(predicate) => store_relation(predicate, 2),
                        EdgeSource::Derived(_) => None,
                    };
                    let right_stored = match right_source {
                        EdgeSource::Store(predicate) => store_relation(predicate, 2),
                        EdgeSource::Derived(_) => None,
                    };
                    let left_rows = match (left_source, left_stored.as_deref()) {
                        (EdgeSource::Store(_), Some(s)) => s.rows(),
                        (EdgeSource::Store(_), None) => continue,
                        (EdgeSource::Derived(id), _) => tables[*id].rows(),
                    };
                    let right_rows = match (right_source, right_stored.as_deref()) {
                        (EdgeSource::Store(_), Some(s)) => s.rows(),
                        (EdgeSource::Store(_), None) => continue,
                        (EdgeSource::Derived(id), _) => tables[*id].rows(),
                    };
                    if left_rows.is_empty() || right_rows.is_empty() {
                        continue;
                    }
                    let Some(l_edges) = map_directed_edges(left_rows, *left_swap, &row_pos, true)
                    else {
                        return false;
                    };
                    let Some(r_edges) = map_directed_edges(right_rows, *right_swap, &col_pos, true)
                    else {
                        return false;
                    };
                    if !l_edges.is_empty() && !r_edges.is_empty() {
                        bilinear_csrs.push((
                            DenseCsr::build(&l_edges, num_rows),
                            DenseCsr::build(&r_edges, num_cols),
                        ));
                    }
                }
            }
        }

        // Branching guard for Copy-only strata: a degree-1 chain (every destination has
        // in-degree <= 1) converges in O(N) sequential rounds where GPU barrier latency
        // loses to a single CPU core. Bypass when thresholds are explicitly zeroed.
        if self.min_matrix_words > 0 && !has_load && !has_store && !has_bilinear {
            let total_edges: usize = copy_csrs.iter().map(|csr| csr.sources.len()).sum();
            let max_in_deg: u32 = copy_csrs
                .iter()
                .flat_map(|csr| csr.offsets.windows(2).map(|w| w[1] - w[0]))
                .max()
                .unwrap_or(0);
            if max_in_deg <= 1 || total_edges <= num_rows {
                return false;
            }
        }

        // Wait for the device only now that the stratum is known to go to the GPU.
        let Some(gpu) = self.gpu() else {
            return false;
        };
        let limits = gpu.device.limits();
        let max_binding =
            usize::try_from(limits.max_storage_buffer_binding_size).unwrap_or(usize::MAX);
        let max_buffer = usize::try_from(limits.max_buffer_size).unwrap_or(usize::MAX);
        if matrix_bytes > max_binding || matrix_bytes > max_buffer {
            return false;
        }

        // Check edge buffer sizes against device limits.
        for csr in &copy_csrs {
            if csr.sources.len().saturating_mul(4) > max_binding
                || csr.offsets.len().saturating_mul(4) > max_binding
            {
                return false;
            }
        }
        for (l_csr, r_csr) in &bilinear_csrs {
            if l_csr.sources.len().saturating_mul(4) > max_binding
                || l_csr.offsets.len().saturating_mul(4) > max_binding
                || r_csr.sources.len().saturating_mul(4) > max_binding
                || r_csr.offsets.len().saturating_mul(4) > max_binding
            {
                return false;
            }
        }
        for edges in load_edges.iter().chain(&store_edges) {
            if edges.len().saturating_mul(std::mem::size_of::<GpuEdge>()) > max_binding {
                return false;
            }
        }

        // Seed `full` (and `delta` only if distinct from `full`), `changed`, and `changed_cols`.
        let full_eq_delta = seed_delta.start == 0 && seed_delta.end == tables[head].rows().len();
        let mut full_host = vec![0_u32; matrix_words];
        let mut delta_host = if full_eq_delta {
            Vec::new()
        } else {
            vec![0_u32; matrix_words]
        };
        let mut changed_host = vec![0_u32; num_rows];
        let mut changed_cols_host = vec![0_u32; stride];

        let seed_rows = tables[head].rows();
        for at in 0..seed_rows.len() {
            let row = seed_rows.row(at);
            let (r_num, c_num) = if plan.transposed {
                (row[1], row[0])
            } else {
                (row[0], row[1])
            };
            let (Some(r), Some(c)) = (row_pos.position(r_num), col_pos.position(c_num)) else {
                return false;
            };
            let idx = (r as usize) * stride + ((c as usize) >> 5);
            let mask = 1_u32 << (c & 31);
            full_host[idx] |= mask;
            if full_eq_delta {
                changed_host[r as usize] = 1;
            } else if seed_delta.contains(&at) {
                delta_host[idx] |= mask;
                changed_host[r as usize] = 1;
            }
        }
        if has_load {
            for (c, &r) in col_to_row.iter().enumerate() {
                if r != NO_ROW && changed_host[r as usize] != 0 {
                    changed_cols_host[c >> 5] |= 1_u32 << (c & 31);
                }
            }
        }

        // If every rule had zero active edges, round 0 is already the fixpoint!
        if copy_csrs.is_empty()
            && load_edges.is_empty()
            && store_edges.is_empty()
            && bilinear_csrs.is_empty()
        {
            tables[head].complete();
            return true;
        }

        let Some(full_result) = gpu.execute_matrix_fixpoint(
            num_rows,
            num_cols,
            stride,
            &full_host,
            (!full_eq_delta).then_some(delta_host.as_slice()),
            &changed_host,
            &changed_cols_host,
            &col_to_row,
            &copy_csrs,
            &load_edges,
            &store_edges,
            &bilinear_csrs,
        ) else {
            return false;
        };

        let derived_rows = unpack_matrix_rows(
            &full_result,
            num_rows,
            stride,
            plan.transposed,
            &row_pos,
            &col_pos,
        );
        tables[head].replace_complete_rows(derived_rows);
        #[cfg(test)]
        self.dispatched_strata.fetch_add(1, Ordering::Relaxed);
        true
    }
}

impl Gpu {
    #[allow(clippy::too_many_arguments)]
    fn execute_matrix_fixpoint(
        &self,
        num_rows: usize,
        num_cols: usize,
        stride: usize,
        full_host: &[u32],
        delta_host: Option<&[u32]>,
        changed_host: &[u32],
        changed_cols_host: &[u32],
        col_to_row: &[u32],
        copy_csrs: &[DstCsr],
        load_edges: &[Vec<GpuEdge>],
        store_edges: &[Vec<GpuEdge>],
        bilinear_csrs: &[(DenseCsr, DenseCsr)],
    ) -> Option<Vec<u32>> {
        let num_rows_u32 = u32::try_from(num_rows).ok()?;
        let num_cols_u32 = u32::try_from(num_cols).ok()?;
        let stride_u32 = u32::try_from(stride).ok()?;
        let row_flags_bytes = u64::try_from(num_rows.checked_mul(4)?).ok()?;
        let matrix_bytes = u64::try_from(full_host.len().checked_mul(4)?).ok()?;

        let b_full = self.storage_init("full", full_host, wgpu::BufferUsages::COPY_SRC);
        let b_delta = match delta_host {
            Some(delta) => self.storage_init("delta", delta, wgpu::BufferUsages::empty()),
            None => {
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("delta"),
                    size: matrix_bytes.max(4),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut init_enc =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("datafox-init-delta"),
                        });
                init_enc.copy_buffer_to_buffer(&b_full, 0, &buf, 0, matrix_bytes);
                self.queue.submit(Some(init_enc.finish()));
                buf
            }
        };
        // Which chunks of `WG_SIZE` words of each row's delta have a bit: a bit each.
        let num_chunks = stride.div_ceil(WG_SIZE as usize);
        let chunk_words = num_chunks.div_ceil(32);
        if chunk_words > MAX_CHUNK_WORDS {
            return None;
        }
        let delta_chunks_host: Vec<u32> = delta_host
            .unwrap_or(full_host)
            .par_chunks(stride.max(1))
            .flat_map_iter(|row| {
                let mut flags = vec![0_u32; chunk_words];
                for (k, chunk) in row.chunks(WG_SIZE as usize).enumerate() {
                    if chunk.iter().any(|&word| word != 0) {
                        flags[k / 32] |= 1 << (k % 32);
                    }
                }
                flags
            })
            .collect();
        let b_delta_chunks = self.storage_init(
            "delta_chunks",
            &delta_chunks_host,
            wgpu::BufferUsages::empty(),
        );
        // Each round's sparse deltas: rows with few nonzero words list them, as pairs.
        // Rows start read whole (`SPARSE_DENSE`), as their first delta came from the host.
        // Only a load reads them, of rows of more than one chunk.
        let sparse_capacity = if load_edges.is_empty() || num_chunks < 2 {
            0
        } else {
            (full_host.len() / SPARSE_FRACTION).min(MAX_SPARSE_PAIRS)
        };
        let b_sparse = self.storage_zero("sparse", u64::try_from(sparse_capacity.max(1) * 8).ok()?);
        let b_sparse_at = self.storage_zero("sparse_at", row_flags_bytes);
        let b_sparse_len = self.storage_init(
            "sparse_len",
            &vec![SPARSE_DENSE; num_rows],
            wgpu::BufferUsages::empty(),
        );
        let b_sparse_cursor =
            self.storage_init("sparse_cursor", &[0_u32], wgpu::BufferUsages::COPY_DST);
        let b_staged = self.storage_zero("staged", matrix_bytes);
        let b_ch0 = self.storage_init("ch0", changed_host, wgpu::BufferUsages::empty());
        let b_ch1 = self.storage_zero("ch1", row_flags_bytes);
        let b_dirty = self.storage_zero("dirty", row_flags_bytes);
        let b_changed_cols = self.storage_init(
            "changed_cols",
            changed_cols_host,
            wgpu::BufferUsages::empty(),
        );
        let b_col_to_row = if col_to_row.is_empty() {
            self.storage_init("col_to_row_dummy", &[NO_ROW], wgpu::BufferUsages::empty())
        } else {
            self.storage_init("col_to_row", col_to_row, wgpu::BufferUsages::empty())
        };
        let b_round_new = self.storage_init(
            "round_new",
            &[0_u32],
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let b_round_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("round_new_readback"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let common_params = MatrixParams {
            num_rows: num_rows_u32,
            num_cols: num_cols_u32,
            stride: stride_u32,
            num_items: num_rows_u32,
            num_chunks: u32::try_from(num_chunks).ok()?,
            chunk_words: u32::try_from(chunk_words).ok()?,
            sparse_capacity: u32::try_from(sparse_capacity).ok()?,
            _pad2: 0,
        };
        let u_common = self.uniform_init("matrix_params", &common_params);

        // Pre-build 2-phase bind groups (phase 0: cur=ch0, next=ch1; phase 1: cur=ch1, next=ch0)
        // so zero bind groups are allocated inside the fixpoint loop.
        let mut csr_dispatches: Vec<(u32, [wgpu::BindGroup; 2])> =
            Vec::with_capacity(copy_csrs.len());
        for csr in copy_csrs {
            let count = u32::try_from(csr.dst_rows.len()).ok()?;
            let b_dst = self.storage_init("csr_dst", &csr.dst_rows, wgpu::BufferUsages::empty());
            let b_off = self.storage_init("csr_off", &csr.offsets, wgpu::BufferUsages::empty());
            let b_src = self.storage_init("csr_src", &csr.sources, wgpu::BufferUsages::empty());
            let u_p = self.uniform_init(
                "csr_params",
                &MatrixParams {
                    num_items: count,
                    ..common_params
                },
            );
            let layout = self.pipelines.matrix_or_csr.get_bind_group_layout(0);
            let make_bg = |cur_ch: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_csr"),
                    layout: &layout,
                    entries: &[
                        bg_entry(0, &b_dst),
                        bg_entry(1, &b_off),
                        bg_entry(2, &b_src),
                        bg_entry(3, &b_delta),
                        bg_entry(4, cur_ch),
                        bg_entry(5, &b_staged),
                        bg_entry(6, &b_dirty),
                        bg_entry(7, &u_p),
                        bg_entry(8, &b_delta_chunks),
                    ],
                })
            };
            csr_dispatches.push((count, [make_bg(&b_ch0), make_bg(&b_ch1)]));
        }

        let mut load_dispatches: Vec<(u32, [wgpu::BindGroup; 2])> =
            Vec::with_capacity(load_edges.len());
        for edges in load_edges {
            let count = u32::try_from(edges.len()).ok()?;
            let b_edges = self.storage_init("load_edges", edges, wgpu::BufferUsages::empty());
            let u_p = self.uniform_init(
                "load_params",
                &MatrixParams {
                    num_items: count,
                    ..common_params
                },
            );
            let layout = self.pipelines.matrix_or_load.get_bind_group_layout(0);
            let make_bg = |cur_ch: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_load"),
                    layout: &layout,
                    entries: &[
                        bg_entry(0, &b_edges),
                        bg_entry(1, &b_full),
                        bg_entry(2, &b_delta),
                        bg_entry(3, cur_ch),
                        bg_entry(4, &b_changed_cols),
                        bg_entry(5, &b_col_to_row),
                        bg_entry(6, &b_staged),
                        bg_entry(7, &b_dirty),
                        bg_entry(8, &u_p),
                        bg_entry(9, &b_delta_chunks),
                        bg_entry(10, &b_sparse),
                        bg_entry(11, &b_sparse_at),
                        bg_entry(12, &b_sparse_len),
                    ],
                })
            };
            load_dispatches.push((count, [make_bg(&b_ch0), make_bg(&b_ch1)]));
        }

        let mut store_dispatches: Vec<(u32, [wgpu::BindGroup; 2])> =
            Vec::with_capacity(store_edges.len());
        for edges in store_edges {
            let count = u32::try_from(edges.len()).ok()?;
            let b_edges = self.storage_init("store_edges", edges, wgpu::BufferUsages::empty());
            let u_p = self.uniform_init(
                "store_params",
                &MatrixParams {
                    num_items: count,
                    ..common_params
                },
            );
            let layout = self.pipelines.matrix_or_store.get_bind_group_layout(0);
            let make_bg = |cur_ch: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_store"),
                    layout: &layout,
                    entries: &[
                        bg_entry(0, &b_edges),
                        bg_entry(1, &b_full),
                        bg_entry(2, &b_delta),
                        bg_entry(3, cur_ch),
                        bg_entry(4, &b_col_to_row),
                        bg_entry(5, &b_staged),
                        bg_entry(6, &b_dirty),
                        bg_entry(7, &u_p),
                    ],
                })
            };
            store_dispatches.push((count, [make_bg(&b_ch0), make_bg(&b_ch1)]));
        }

        let mut bilinear_dispatches: Vec<[wgpu::BindGroup; 2]> =
            Vec::with_capacity(bilinear_csrs.len());
        for (l_csr, r_csr) in bilinear_csrs {
            let b_lo = self.storage_init("bl_l_off", &l_csr.offsets, wgpu::BufferUsages::empty());
            let b_ls = self.storage_init("bl_l_src", &l_csr.sources, wgpu::BufferUsages::empty());
            let b_ro = self.storage_init("bl_r_off", &r_csr.offsets, wgpu::BufferUsages::empty());
            let b_rs = self.storage_init("bl_r_src", &r_csr.sources, wgpu::BufferUsages::empty());
            let layout = self.pipelines.matrix_bilinear_csr.get_bind_group_layout(0);
            let make_bg = |cur_ch: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_bilinear"),
                    layout: &layout,
                    entries: &[
                        bg_entry(0, &b_lo),
                        bg_entry(1, &b_ls),
                        bg_entry(2, &b_ro),
                        bg_entry(3, &b_rs),
                        bg_entry(4, &b_delta),
                        bg_entry(5, cur_ch),
                        bg_entry(6, &b_staged),
                        bg_entry(7, &b_dirty),
                        bg_entry(8, &u_common),
                        bg_entry(9, &b_delta_chunks),
                    ],
                })
            };
            bilinear_dispatches.push([make_bg(&b_ch0), make_bg(&b_ch1)]);
        }

        let commit_layout = self.pipelines.matrix_commit_dirty.get_bind_group_layout(0);
        let bg_commit = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_commit_0"),
                layout: &commit_layout,
                entries: &[
                    bg_entry(0, &b_full),
                    bg_entry(1, &b_delta),
                    bg_entry(2, &b_staged),
                    bg_entry(3, &b_ch0),
                    bg_entry(4, &b_dirty),
                    bg_entry(5, &b_ch1),
                    bg_entry(6, &b_round_new),
                    bg_entry(7, &u_common),
                    bg_entry(8, &b_delta_chunks),
                    bg_entry(9, &b_sparse),
                    bg_entry(10, &b_sparse_at),
                    bg_entry(11, &b_sparse_len),
                    bg_entry(12, &b_sparse_cursor),
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_commit_1"),
                layout: &commit_layout,
                entries: &[
                    bg_entry(0, &b_full),
                    bg_entry(1, &b_delta),
                    bg_entry(2, &b_staged),
                    bg_entry(3, &b_ch1),
                    bg_entry(4, &b_dirty),
                    bg_entry(5, &b_ch0),
                    bg_entry(6, &b_round_new),
                    bg_entry(7, &u_common),
                    bg_entry(8, &b_delta_chunks),
                    bg_entry(9, &b_sparse),
                    bg_entry(10, &b_sparse_at),
                    bg_entry(11, &b_sparse_len),
                    bg_entry(12, &b_sparse_cursor),
                ],
            }),
        ];

        let rcols_layout = self.pipelines.refresh_changed_cols.get_bind_group_layout(0);
        let bg_rcols = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_rcols_0"),
                layout: &rcols_layout,
                entries: &[
                    bg_entry(0, &b_ch1),
                    bg_entry(1, &b_col_to_row),
                    bg_entry(2, &b_changed_cols),
                    bg_entry(3, &u_common),
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_rcols_1"),
                layout: &rcols_layout,
                entries: &[
                    bg_entry(0, &b_ch0),
                    bg_entry(1, &b_col_to_row),
                    bg_entry(2, &b_changed_cols),
                    bg_entry(3, &u_common),
                ],
            }),
        ];

        let stride_n_wg = stride_u32.div_ceil(WG_SIZE);
        let has_load = !load_dispatches.is_empty();

        // Adaptive batch size: starts small (4 rounds) so short fixpoints exit promptly,
        // and doubles up to `MAX_BATCH_ROUNDS` per submission to amortize CPU↔GPU sync on long runs.
        // `b_round_new` is cleared only once before the final commit of each batch, avoiding
        // mid-loop blit encoder switches.
        let mut batch_rounds: usize = 4;
        let mut phase: usize = 0;
        loop {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("datafox-matrix-batch"),
                });
            for r in 0..batch_rounds {
                for (count, bgs) in &csr_dispatches {
                    dispatch_pass(
                        "matrix_or_csr",
                        &mut encoder,
                        &self.pipelines.matrix_or_csr,
                        &bgs[phase],
                        *count,
                    );
                }
                for bgs in &bilinear_dispatches {
                    dispatch_pass(
                        "matrix_bilinear_csr",
                        &mut encoder,
                        &self.pipelines.matrix_bilinear_csr,
                        &bgs[phase],
                        num_rows_u32,
                    );
                }
                if !load_dispatches.is_empty() || !store_dispatches.is_empty() {
                    // `Load` and `Store` both only read immutable round buffers and atomically
                    // accumulate into `staged` / `dirty`, so they run safely in one pass.
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("matrix_or_load_store"),
                        timestamp_writes: None,
                    });
                    for (count, bgs) in &load_dispatches {
                        dispatch_in_pass(
                            &mut pass,
                            &self.pipelines.matrix_or_load,
                            &bgs[phase],
                            *count,
                        );
                    }
                    for (count, bgs) in &store_dispatches {
                        dispatch_in_pass(
                            &mut pass,
                            &self.pipelines.matrix_or_store,
                            &bgs[phase],
                            *count,
                        );
                    }
                }
                if r + 1 == batch_rounds {
                    encoder.clear_buffer(&b_round_new, 0, None);
                }
                encoder.clear_buffer(&b_sparse_cursor, 0, None);
                dispatch_pass(
                    "matrix_commit_dirty",
                    &mut encoder,
                    &self.pipelines.matrix_commit_dirty,
                    &bg_commit[phase],
                    num_rows_u32,
                );
                if has_load {
                    dispatch_pass(
                        "refresh_changed_cols",
                        &mut encoder,
                        &self.pipelines.refresh_changed_cols,
                        &bg_rcols[phase],
                        stride_n_wg,
                    );
                }
                phase ^= 1;
            }
            encoder.copy_buffer_to_buffer(&b_round_new, 0, &b_round_read, 0, 4);
            self.queue.submit(Some(encoder.finish()));

            let added = self.read_u32(&b_round_read)?;
            if added == 0 {
                break;
            }
            batch_rounds = (batch_rounds * 2).min(MAX_BATCH_ROUNDS);
        }

        let b_full_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full_readback"),
            size: matrix_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("datafox-matrix-readback"),
            });
        encoder.copy_buffer_to_buffer(&b_full, 0, &b_full_read, 0, matrix_bytes);
        self.queue.submit(Some(encoder.finish()));

        self.read_u32_vec(&b_full_read, full_host.len())
    }
}

impl GpuAccelerator {
    fn try_run_frontier_stratum(
        &self,
        stratum: &Stratum,
        head: usize,
        seed_delta: Range<usize>,
        tables: &mut [Table],
        store_relation: &mut dyn FnMut(&str, usize) -> Option<Arc<Stored>>,
    ) -> bool {
        let Some(plan) = FrontierPlan::recognize(stratum, head) else {
            return false;
        };
        let pos = {
            let Some(positions) = tables[head].column_positions() else {
                return false;
            };
            let [only] = positions.as_slice() else {
                return false;
            };
            (*only).clone()
        };
        let num_nodes = pos.len();
        if num_nodes == 0 {
            return false;
        }

        let mut total_edges = 0_usize;
        let mut sources: Vec<(Option<Arc<Stored>>, Option<usize>, bool)> =
            Vec::with_capacity(plan.edges.len());
        for (source, swap) in &plan.edges {
            match source {
                EdgeSource::Store(predicate) => {
                    if let Some(stored) = store_relation(predicate, 2) {
                        total_edges += stored.rows().len();
                        sources.push((Some(stored), None, *swap));
                    }
                }
                EdgeSource::Derived(id) => {
                    total_edges += tables[*id].rows().len();
                    sources.push((None, Some(*id), *swap));
                }
            }
        }
        if total_edges < self.min_frontier_edges {
            return false;
        }
        if total_edges == 0 {
            tables[head].complete();
            return true;
        }

        let Some(gpu) = self.gpu() else {
            return false;
        };
        let limits = gpu.device.limits();
        let max_binding =
            usize::try_from(limits.max_storage_buffer_binding_size).unwrap_or(usize::MAX);
        let max_buffer = usize::try_from(limits.max_buffer_size).unwrap_or(usize::MAX);
        let limit = max_binding.min(max_buffer);
        let visited_words = num_nodes.div_ceil(32);
        if total_edges.saturating_mul(4) > limit
            || (num_nodes + 1).saturating_mul(4) > limit
            || visited_words.saturating_mul(4) > limit
        {
            return false;
        }

        // Fast path for a single `Stored` binary edge relation over `Positions::Below(num_nodes)`:
        // reuse cached GPU CSR buffers across evaluations (via `Weak<Stored>`) and, on miss,
        // reuse `Stored::grouped`'s parallel payload-only CSR directly instead of rebuilding
        // single-threaded.
        let cached_buffers: Option<(Arc<wgpu::Buffer>, Arc<wgpu::Buffer>, usize)> =
            if let [(Some(stored), None, swap)] = sources.as_slice()
                && matches!(pos, Positions::Below(_))
            {
                let (src_col, dst_col) = if *swap { (1, 0) } else { (0, 1) };
                let ranges = stored.column_ranges();
                let dst_fits = ranges
                    .get(dst_col)
                    .is_some_and(|r| !r.has_numbered && (r.bound as usize) <= num_nodes);
                let src_unnumbered = ranges.get(src_col).is_some_and(|r| !r.has_numbered);
                if dst_fits && src_unnumbered {
                    if let Some(hit) = self.lookup_frontier_csr(stored, *swap, num_nodes) {
                        Some(hit)
                    } else {
                        let grouped = stored.grouped(&[src_col]);
                        grouped.dense_csr(num_nodes).map(|(offsets, neighbors)| {
                            let edge_count = neighbors.len();
                            let b_offsets = Arc::new(gpu.storage_init(
                                "r_offsets_cached",
                                &offsets,
                                wgpu::BufferUsages::empty(),
                            ));
                            let b_neighbors = Arc::new(gpu.storage_init(
                                "r_neighbors_cached",
                                neighbors,
                                wgpu::BufferUsages::empty(),
                            ));
                            self.insert_frontier_csr(
                                stored,
                                *swap,
                                num_nodes,
                                edge_count,
                                Arc::clone(&b_offsets),
                                Arc::clone(&b_neighbors),
                            );
                            (b_offsets, b_neighbors, edge_count)
                        })
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let (b_offsets, b_neighbors, edge_count) = if let Some(cached) = cached_buffers {
            cached
        } else {
            // General CSR path (multiple edge relations or compacted `Positions::Some`).
            let mut degree = vec![0_u32; num_nodes];
            let mut edge_count = 0_usize;
            for (stored, derived_id, swap) in &sources {
                let rows = match (stored.as_deref(), *derived_id) {
                    (Some(s), None) => s.rows(),
                    (None, Some(id)) => tables[id].rows(),
                    _ => unreachable!("each source is store or derived"),
                };
                let (src_col, dst_col) = if *swap { (1, 0) } else { (0, 1) };
                for row in rows.each(0..rows.len()) {
                    let Some(u) = pos.position(row[src_col]) else {
                        continue;
                    };
                    let Some(_) = pos.position(row[dst_col]) else {
                        // Destination falls outside `pos`: fall back to CPU so no tuple is lost.
                        return false;
                    };
                    degree[u as usize] += 1;
                    edge_count += 1;
                }
            }
            if edge_count == 0 {
                tables[head].complete();
                return true;
            }
            let mut offsets = vec![0_u32; num_nodes + 1];
            for i in 0..num_nodes {
                offsets[i + 1] = offsets[i] + degree[i];
            }
            let mut cursor = offsets[..num_nodes].to_vec();
            let mut neighbors = vec![0_u32; edge_count];
            for (stored, derived_id, swap) in &sources {
                let rows = match (stored.as_deref(), *derived_id) {
                    (Some(s), None) => s.rows(),
                    (None, Some(id)) => tables[id].rows(),
                    _ => unreachable!("each source is store or derived"),
                };
                let (src_col, dst_col) = if *swap { (1, 0) } else { (0, 1) };
                for row in rows.each(0..rows.len()) {
                    let Some(u) = pos.position(row[src_col]) else {
                        continue;
                    };
                    let Some(v) = pos.position(row[dst_col]) else {
                        return false;
                    };
                    let at = cursor[u as usize] as usize;
                    neighbors[at] = v;
                    cursor[u as usize] += 1;
                }
            }
            (
                Arc::new(gpu.storage_init("r_offsets", &offsets, wgpu::BufferUsages::empty())),
                Arc::new(gpu.storage_init("r_neighbors", &neighbors, wgpu::BufferUsages::empty())),
                edge_count,
            )
        };
        if edge_count == 0 {
            tables[head].complete();
            return true;
        }

        let mut visited_host = vec![0_u32; visited_words];
        let mut frontier_host = Vec::with_capacity(seed_delta.len());
        let seed_rows = tables[head].rows();
        for at in 0..seed_rows.len() {
            let Some(u) = pos.position(seed_rows.row(at)[0]) else {
                return false;
            };
            visited_host[(u as usize) >> 5] |= 1_u32 << (u & 31);
            if seed_delta.contains(&at) {
                frontier_host.push(u);
            }
        }
        if frontier_host.is_empty() {
            tables[head].complete();
            return true;
        }

        let Some(visited_result) = gpu.execute_frontier_fixpoint(
            num_nodes,
            &b_offsets,
            &b_neighbors,
            &visited_host,
            &frontier_host,
        ) else {
            return false;
        };

        let derived_rows = unpack_unary_bits(&visited_result, num_nodes, &pos);
        tables[head].replace_complete_rows(derived_rows);
        #[cfg(test)]
        self.dispatched_strata.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Tries to execute a non-recursive single-rule `H(X, count(Y)) :- E(X, Y)` (or swapped)
    /// stratum on the GPU by reusing the cached dense CSR of `E`. Returns `true` if the
    /// stratum's complete table was populated, or `false` to fall back to CPU.
    pub(crate) fn try_run_aggregate_stratum(
        &self,
        stratum: &Stratum,
        tables: &mut [Table],
        store_relation: &mut dyn FnMut(&str, usize) -> Option<Arc<Stored>>,
    ) -> bool {
        let [(_, head)] = stratum.relations.as_slice() else {
            return false;
        };
        let [rule] = stratum.rules.as_slice() else {
            return false;
        };
        if rule.head != *head || !rule.recursive.is_empty() || tables[*head].len() != 0 {
            return false;
        }
        let Made::Aggregated(agg) = &rule.made else {
            return false;
        };
        let (key_slot, val_slot, key_first) = match agg.terms.as_slice() {
            [
                Aggregated::Key(Projected::Slot(k)),
                Aggregated::Of {
                    aggregate: Aggregate::Count,
                    slot: v,
                },
            ] => (*k, *v, true),
            [
                Aggregated::Of {
                    aggregate: Aggregate::Count,
                    slot: v,
                },
                Aggregated::Key(Projected::Slot(k)),
            ] => (*k, *v, false),
            _ => return false,
        };
        if key_slot == val_slot {
            return false;
        }
        let Some(atoms) = rule.body.simple_atoms() else {
            return false;
        };
        let [atom] = atoms.as_slice() else {
            return false;
        };
        if atom.args.len() != 2 || !matches!(atom.source, Source::Store) {
            return false;
        }
        let swap = if atom.args[0] == key_slot && atom.args[1] == val_slot {
            false
        } else if atom.args[0] == val_slot && atom.args[1] == key_slot {
            true
        } else {
            return false;
        };

        let Some(stored) = store_relation(atom.predicate, 2) else {
            return false;
        };
        if stored.rows().len() < self.min_frontier_edges {
            return false;
        }
        let src_col = usize::from(swap);
        let Some(key_range) = stored.column_ranges().get(src_col) else {
            return false;
        };
        if key_range.has_numbered || key_range.bound == 0 {
            return false;
        }
        let num_nodes = key_range.bound as usize;
        if num_nodes > MAX_COUNT_NODES {
            return false;
        }
        let Some(gpu) = self.gpu() else {
            return false;
        };
        let max_binding = gpu.device.limits().max_storage_buffer_binding_size as usize;
        let max_buf = gpu.device.limits().max_buffer_size as usize;
        let limit = max_binding.min(max_buf);
        if (num_nodes + 1).saturating_mul(4) > limit
            || stored.rows().len().saturating_mul(4) > limit
        {
            return false;
        }

        let (b_offsets, b_neighbors, edge_count) =
            if let Some(hit) = self.lookup_frontier_csr(&stored, swap, num_nodes) {
                hit
            } else {
                let grouped = stored.grouped(&[src_col]);
                let Some((offsets, neighbors)) = grouped.dense_csr(num_nodes) else {
                    return false;
                };
                let edge_count = neighbors.len();
                let b_offsets = Arc::new(gpu.storage_init(
                    "r_offsets_cached",
                    &offsets,
                    wgpu::BufferUsages::empty(),
                ));
                let b_neighbors = Arc::new(gpu.storage_init(
                    "r_neighbors_cached",
                    neighbors,
                    wgpu::BufferUsages::empty(),
                ));
                self.insert_frontier_csr(
                    &stored,
                    swap,
                    num_nodes,
                    edge_count,
                    Arc::clone(&b_offsets),
                    Arc::clone(&b_neighbors),
                );
                (b_offsets, b_neighbors, edge_count)
            };
        if edge_count == 0 {
            tables[*head].complete();
            return true;
        }

        let Some((mut counts, overflow)) =
            gpu.execute_count_distinct(num_nodes, &b_offsets, &b_neighbors)
        else {
            return false;
        };

        // Fix up rare high-degree hubs (`deg > 64`, marked `NO_ROW`) on CPU using the same CSR.
        if overflow != 0 {
            let grouped = stored.grouped(&[src_col]);
            let Some((offsets, neighbors)) = grouped.dense_csr(num_nodes) else {
                return false;
            };
            let mut seen = FxHashSet::default();
            for (u, count) in counts.iter_mut().enumerate() {
                if *count == NO_ROW {
                    let start = offsets[u] as usize;
                    let end = offsets[u + 1] as usize;
                    seen.clear();
                    for &v in &neighbors[start..end] {
                        seen.insert(v);
                    }
                    let Ok(distinct) = u32::try_from(seen.len()) else {
                        return false;
                    };
                    if distinct >= NUMBERED {
                        return false;
                    }
                    *count = distinct;
                }
            }
        }

        let derived_rows = pack_key_count_rows(&counts, key_first);
        tables[*head].replace_complete_rows(derived_rows);
        #[cfg(test)]
        self.dispatched_strata.fetch_add(1, Ordering::Relaxed);
        true
    }
}

impl Gpu {
    fn execute_count_distinct(
        &self,
        num_nodes: usize,
        b_offsets: &wgpu::Buffer,
        b_neighbors: &wgpu::Buffer,
    ) -> Option<(Vec<u32>, u32)> {
        let num_nodes_u32 = u32::try_from(num_nodes).ok()?;
        let counts_bytes = u64::try_from(num_nodes.max(1).checked_mul(4)?).ok()?;
        let b_counts = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cd_counts"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b_counts_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cd_counts_read"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let b_overflow = self.storage_init("cd_overflow", &[0_u32], wgpu::BufferUsages::COPY_SRC);
        let b_overflow_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cd_overflow_read"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let u_params = self.uniform_init(
            "cd_params",
            &ReachParams {
                frontier_len: num_nodes_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let layout = self.pipelines.count_distinct_csr.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_count_distinct"),
            layout: &layout,
            entries: &[
                bg_entry(0, b_offsets),
                bg_entry(1, b_neighbors),
                bg_entry(2, &b_counts),
                bg_entry(3, &b_overflow),
                bg_entry(4, &u_params),
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("datafox-count-distinct"),
            });
        dispatch_pass(
            "count_distinct_csr",
            &mut encoder,
            &self.pipelines.count_distinct_csr,
            &bg,
            num_nodes_u32.div_ceil(WG_SIZE),
        );
        encoder.copy_buffer_to_buffer(&b_counts, 0, &b_counts_read, 0, counts_bytes);
        encoder.copy_buffer_to_buffer(&b_overflow, 0, &b_overflow_read, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        let overflow = self.read_u32(&b_overflow_read)?;
        let counts = self.read_u32_vec(&b_counts_read, num_nodes)?;
        Some((counts, overflow))
    }
}

impl GpuAccelerator {
    fn lookup_frontier_csr(
        &self,
        stored: &Arc<Stored>,
        swap: bool,
        num_nodes: usize,
    ) -> Option<(Arc<wgpu::Buffer>, Arc<wgpu::Buffer>, usize)> {
        let mut cache = self.frontier_cache.lock().ok()?;
        cache.retain(|entry| entry.stored.strong_count() > 0);
        cache.iter().find_map(|entry| {
            let strong = entry.stored.upgrade()?;
            (Arc::ptr_eq(&strong, stored) && entry.swap == swap && entry.num_nodes == num_nodes)
                .then(|| {
                    (
                        Arc::clone(&entry.b_offsets),
                        Arc::clone(&entry.b_neighbors),
                        entry.edge_count,
                    )
                })
        })
    }

    fn insert_frontier_csr(
        &self,
        stored: &Arc<Stored>,
        swap: bool,
        num_nodes: usize,
        edge_count: usize,
        b_offsets: Arc<wgpu::Buffer>,
        b_neighbors: Arc<wgpu::Buffer>,
    ) {
        let Ok(mut cache) = self.frontier_cache.lock() else {
            return;
        };
        cache.retain(|entry| entry.stored.strong_count() > 0);
        if cache.len() >= MAX_CACHED_FRONTIER_CSRS {
            cache.remove(0);
        }
        cache.push(CachedFrontierCsr {
            stored: Arc::downgrade(stored),
            swap,
            num_nodes,
            edge_count,
            b_offsets,
            b_neighbors,
        });
    }
}

impl Gpu {
    fn execute_frontier_fixpoint(
        &self,
        num_nodes: usize,
        b_offsets: &wgpu::Buffer,
        b_neighbors: &wgpu::Buffer,
        visited_host: &[u32],
        frontier_host: &[u32],
    ) -> Option<Vec<u32>> {
        let frontier_bytes = u64::try_from(num_nodes.max(1).checked_mul(4)?).ok()?;
        let visited_bytes = u64::try_from(visited_host.len().checked_mul(4)?).ok()?;

        let b_visited = self.storage_init("r_visited", visited_host, wgpu::BufferUsages::COPY_SRC);
        let b_f0 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("r_f0"),
            size: frontier_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let b_f1 = self.storage_zero("r_f1", frontier_bytes);
        self.queue
            .write_buffer(&b_f0, 0, bytemuck::cast_slice(frontier_host));

        // Two frontier counters: a round reads one and appends to the other.
        let counter = |label, value: u32| {
            self.storage_init(
                label,
                &[value],
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            )
        };
        let start_len = u32::try_from(frontier_host.len()).ok()?;
        let counts = [counter("r_count_0", start_len), counter("r_count_1", 0)];
        let groups = start_len.div_ceil(WG_SIZE);
        let grid_x = groups.min(MAX_WORKGROUPS_PER_DIM);
        let b_args = self.storage_init(
            "r_dispatch_args",
            &[grid_x, groups.div_ceil(grid_x.max(1)).max(1), 1],
            wgpu::BufferUsages::INDIRECT,
        );
        let b_count_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("r_count_read"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frontiers = [&b_f0, &b_f1];
        let step_layout = self.pipelines.reach_step.get_bind_group_layout(0);
        let prepare_layout = self.pipelines.reach_prepare.get_bind_group_layout(0);
        let step: Vec<wgpu::BindGroup> = (0..2)
            .map(|p| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_reach_step"),
                    layout: &step_layout,
                    entries: &[
                        bg_entry(0, b_offsets),
                        bg_entry(1, b_neighbors),
                        bg_entry(2, frontiers[p]),
                        bg_entry(3, &b_visited),
                        bg_entry(4, frontiers[p ^ 1]),
                        bg_entry(5, &counts[p ^ 1]),
                        bg_entry(6, &counts[p]),
                    ],
                })
            })
            .collect();
        let prepare: Vec<wgpu::BindGroup> = (0..2)
            .map(|p| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_reach_prepare"),
                    layout: &prepare_layout,
                    entries: &[
                        bg_entry(0, &counts[p ^ 1]),
                        bg_entry(1, &b_args),
                        bg_entry(2, &counts[p]),
                    ],
                })
            })
            .collect();

        let mut batch = MIN_REACH_BATCH;
        let mut phase = 0_usize;
        // Rounds run in batches on the GPU; the CPU reads the frontier's size once a batch.
        // Rounds after the frontier empties dispatch no workgroups.
        loop {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("datafox-reach-batch"),
                });
            for _ in 0..batch {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("reach_step"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipelines.reach_step);
                    pass.set_bind_group(0, &step[phase], &[]);
                    pass.dispatch_workgroups_indirect(&b_args, 0);
                }
                dispatch_pass(
                    "reach_prepare",
                    &mut encoder,
                    &self.pipelines.reach_prepare,
                    &prepare[phase],
                    1,
                );
                phase ^= 1;
            }
            encoder.copy_buffer_to_buffer(&counts[phase], 0, &b_count_read, 0, 4);
            self.queue.submit(Some(encoder.finish()));
            if self.read_u32(&b_count_read)? == 0 {
                break;
            }
            batch = (batch * 2).min(MAX_REACH_BATCH);
        }

        let b_visited_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("r_visited_readback"),
            size: visited_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("datafox-reach-readback"),
            });
        encoder.copy_buffer_to_buffer(&b_visited, 0, &b_visited_read, 0, visited_bytes);
        self.queue.submit(Some(encoder.finish()));

        self.read_u32_vec(&b_visited_read, visited_host.len())
    }

    fn storage_init<T: Pod>(
        &self,
        label: &str,
        data: &[T],
        extra: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.len() < PARALLEL_UPLOAD_BYTES || !bytes.len().is_multiple_of(4) {
            return self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE | extra,
                });
        }
        // Large uploads: copy into the mapped buffer on every core instead of one memcpy.
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
            mapped_at_creation: true,
        });
        let mapped_ok = bytes
            .par_chunks(UPLOAD_CHUNK_BYTES)
            .enumerate()
            .all(|(at, src)| {
                let start = (at * UPLOAD_CHUNK_BYTES) as u64;
                let end = start + src.len() as u64;
                match buffer.slice(start..end).get_mapped_range_mut() {
                    Ok(mut view) => {
                        view.copy_from_slice(src);
                        true
                    }
                    Err(_) => false,
                }
            });
        buffer.unmap();
        if !mapped_ok {
            self.queue.write_buffer(&buffer, 0, bytes);
        }
        buffer
    }

    fn storage_zero(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn uniform_init<T: Pod>(&self, label: &str, data: &T) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(data),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    fn read_u32(&self, buffer: &wgpu::Buffer) -> Option<u32> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let value = u32::from_ne_bytes(data[..4].try_into().ok()?);
        drop(data);
        buffer.unmap();
        Some(value)
    }

    fn read_u32_vec(&self, buffer: &wgpu::Buffer, len: usize) -> Option<Vec<u32>> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let words: &[u32] = bytemuck::cast_slice(&data);
        let out = words[..len].to_vec();
        drop(data);
        buffer.unmap();
        Some(out)
    }
}

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Dispatches `workgroups` workgroups in a single compute pass using a 2D grid when
/// `workgroups > 65_535`.
fn dispatch_pass(
    label: &'static str,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: u32,
) {
    if workgroups == 0 {
        return;
    }
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    dispatch_in_pass(&mut pass, pipeline, bind_group, workgroups);
}

fn dispatch_in_pass(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: u32,
) {
    if workgroups == 0 {
        return;
    }
    let grid_x = workgroups.min(MAX_WORKGROUPS_PER_DIM);
    let grid_y = workgroups.div_ceil(grid_x);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(grid_x, grid_y, 1);
}

// ---------------------------------------------------------------------------
// Syntactic recognition of GPU-eligible strata (zero predicate-name matching)
// ---------------------------------------------------------------------------

enum EdgeSource<'a> {
    Store(&'a str),
    Derived(usize),
}

enum MatrixRule<'a> {
    /// `H(dst, A) :- E(dst, src), H(src, A)` (or transposed)
    Copy { source: EdgeSource<'a>, swap: bool },
    /// `H(dst, A) :- E(dst, mid), H(mid, target), H(target, A)` (or transposed)
    Load { source: EdgeSource<'a>, swap: bool },
    /// `H(target, A) :- E(p, q), H(p, target), H(q, A)` (or transposed)
    Store { source: EdgeSource<'a>, swap: bool },
    /// `H(X, Y) :- E_left(X, A), H(A, B), E_right(B, Y)` (or transposed)
    Bilinear {
        left_source: EdgeSource<'a>,
        left_swap: bool,
        right_source: EdgeSource<'a>,
        right_swap: bool,
    },
}

struct MatrixPlan<'a> {
    transposed: bool,
    rules: Vec<MatrixRule<'a>>,
}

impl<'a> MatrixPlan<'a> {
    fn recognize(stratum: &'a Stratum, head: usize) -> Option<Self> {
        if let Some(rules) = recognize_matrix_rules(stratum, head, false) {
            return Some(Self {
                transposed: false,
                rules,
            });
        }
        let rules = recognize_matrix_rules(stratum, head, true)?;
        Some(Self {
            transposed: true,
            rules,
        })
    }
}

fn recognize_matrix_rules(
    stratum: &Stratum,
    head: usize,
    transposed: bool,
) -> Option<Vec<MatrixRule<'_>>> {
    let mut rules = Vec::new();
    for rule in &stratum.rules {
        if rule.recursive.is_empty() {
            continue;
        }
        if rule.head != head {
            return None;
        }
        rules.push(recognize_matrix_rule(rule, head, transposed)?);
    }
    (!rules.is_empty()).then_some(rules)
}

fn recognize_matrix_rule(
    rule: &CompiledRule,
    head: usize,
    transposed: bool,
) -> Option<MatrixRule<'_>> {
    let Made::Projected(terms) = &rule.made else {
        return None;
    };
    let [Projected::Slot(h0), Projected::Slot(h1)] = terms.as_slice() else {
        return None;
    };
    if h0 == h1 {
        return None;
    }
    let (head_dst, carried) = if transposed { (*h1, *h0) } else { (*h0, *h1) };

    let atoms = rule.body.simple_atoms()?;
    let mut rec: Vec<&SimpleAtom<'_>> = Vec::new();
    let mut ext: Vec<&SimpleAtom<'_>> = Vec::new();
    for atom in &atoms {
        if *atom.source == Source::Derived(head) {
            if atom.args.len() != 2 {
                return None;
            }
            rec.push(atom);
        } else {
            if atom.args.len() != 2 {
                return None;
            }
            ext.push(atom);
        }
    }
    let h_pair = |atom: &SimpleAtom<'_>| {
        if transposed {
            (atom.args[1], atom.args[0])
        } else {
            (atom.args[0], atom.args[1])
        }
    };

    // Two-sided bilinear step: H(dst_row, dst_col) :- E_left(dst_row, src_row),
    // H(src_row, src_col), E_right(dst_col, src_col) (in any edge orientation).
    if let ([only], [e1, e2]) = (rec.as_slice(), ext.as_slice()) {
        let (src_row, src_col) = h_pair(only);
        if !all_distinct_4(head_dst, carried, src_row, src_col) {
            return None;
        }
        fn make_source<'a>(atom: &SimpleAtom<'a>) -> EdgeSource<'a> {
            match atom.source {
                Source::Store => EdgeSource::Store(atom.predicate),
                Source::Derived(id) => EdgeSource::Derived(*id),
            }
        }
        if let (Some(left_swap), Some(right_swap)) = (
            match_edge(e1.args[0], e1.args[1], head_dst, src_row),
            match_edge(e2.args[0], e2.args[1], carried, src_col),
        ) {
            return Some(MatrixRule::Bilinear {
                left_source: make_source(e1),
                left_swap,
                right_source: make_source(e2),
                right_swap,
            });
        }
        if let (Some(left_swap), Some(right_swap)) = (
            match_edge(e2.args[0], e2.args[1], head_dst, src_row),
            match_edge(e1.args[0], e1.args[1], carried, src_col),
        ) {
            return Some(MatrixRule::Bilinear {
                left_source: make_source(e2),
                left_swap,
                right_source: make_source(e1),
                right_swap,
            });
        }
        return None;
    }

    let [edge] = ext.as_slice() else {
        return None;
    };
    let (eu, ev) = (edge.args[0], edge.args[1]);
    if eu == carried || ev == carried {
        return None;
    }
    let source = match edge.source {
        Source::Store => EdgeSource::Store(edge.predicate),
        Source::Derived(id) => EdgeSource::Derived(*id),
    };

    match rec.as_slice() {
        [only] => {
            let (src, col) = h_pair(only);
            if col != carried || src == carried || src == head_dst {
                return None;
            }
            let swap = match_edge(eu, ev, head_dst, src)?;
            Some(MatrixRule::Copy { source, swap })
        }
        [first, second] => {
            let p1 = h_pair(first);
            let p2 = h_pair(second);
            let (carried_atom, other_atom) = match (
                p1.1 == carried && p1.0 != carried && p2.0 != carried && p2.1 != carried,
                p2.1 == carried && p2.0 != carried && p1.0 != carried && p1.1 != carried,
            ) {
                (true, false) => (p1, p2),
                (false, true) => (p2, p1),
                _ => return None,
            };
            let (c_row, _) = carried_atom;
            let (o_row, o_col) = other_atom;

            // Load: H(head_dst, A) :- E(head_dst, o_row), H(o_row, c_row), H(c_row, A)
            if o_col == c_row
                && all_distinct_4(head_dst, o_row, c_row, carried)
                && let Some(swap) = match_edge(eu, ev, head_dst, o_row)
            {
                return Some(MatrixRule::Load { source, swap });
            }

            // Store: H(head_dst, A) :- E(o_row, c_row), H(o_row, head_dst), H(c_row, A)
            if o_col == head_dst
                && all_distinct_4(o_row, c_row, head_dst, carried)
                && let Some(swap) = match_edge(eu, ev, o_row, c_row)
            {
                return Some(MatrixRule::Store { source, swap });
            }

            None
        }
        _ => None,
    }
}

fn match_edge(eu: usize, ev: usize, want_u: usize, want_v: usize) -> Option<bool> {
    if eu == want_u && ev == want_v {
        Some(false)
    } else if eu == want_v && ev == want_u {
        Some(true)
    } else {
        None
    }
}

fn all_distinct_4(a: usize, b: usize, c: usize, d: usize) -> bool {
    a != b && a != c && a != d && b != c && b != d && c != d
}

struct FrontierPlan<'a> {
    edges: Vec<(EdgeSource<'a>, bool)>,
}

impl<'a> FrontierPlan<'a> {
    fn recognize(stratum: &'a Stratum, head: usize) -> Option<Self> {
        let mut edges = Vec::new();
        for rule in &stratum.rules {
            if rule.recursive.is_empty() {
                continue;
            }
            if rule.head != head {
                return None;
            }
            let Made::Projected(terms) = &rule.made else {
                return None;
            };
            let [Projected::Slot(hy)] = terms.as_slice() else {
                return None;
            };
            let atoms = rule.body.simple_atoms()?;
            let [a, b] = atoms.as_slice() else {
                return None;
            };
            let (rec, ext) = match (
                *a.source == Source::Derived(head),
                *b.source == Source::Derived(head),
            ) {
                (true, false) => (a, b),
                (false, true) => (b, a),
                _ => return None,
            };
            let [hx] = rec.args.as_slice() else {
                return None;
            };
            if hx == hy {
                return None;
            }
            let [eu, ev] = ext.args.as_slice() else {
                return None;
            };
            let swap = match_edge(*eu, *ev, *hx, *hy)?;
            let source = match ext.source {
                Source::Store => EdgeSource::Store(ext.predicate),
                Source::Derived(id) => EdgeSource::Derived(*id),
            };
            edges.push((source, swap));
        }
        (!edges.is_empty()).then_some(Self { edges })
    }
}

// ---------------------------------------------------------------------------
// Host-side CSR construction & parallel bitset unpacking
// ---------------------------------------------------------------------------

struct DstCsr {
    dst_rows: Vec<u32>,
    offsets: Vec<u32>,
    sources: Vec<u32>,
}

/// Dense destination-grouped CSR indexed directly by `0..num_dst` (`offsets.len() == num_dst + 1`).
struct DenseCsr {
    offsets: Vec<u32>,
    sources: Vec<u32>,
}

impl DenseCsr {
    fn build(edges: &[GpuEdge], num_dst: usize) -> Self {
        let mut degree = vec![0_u32; num_dst];
        for e in edges {
            degree[e.u as usize] += 1;
        }
        let mut offsets = vec![0_u32; num_dst + 1];
        for i in 0..num_dst {
            offsets[i + 1] = offsets[i] + degree[i];
        }
        let mut cursor = offsets[..num_dst].to_vec();
        let mut sources = vec![0_u32; edges.len()];
        for e in edges {
            let u = e.u as usize;
            let at = cursor[u] as usize;
            sources[at] = e.v;
            cursor[u] += 1;
        }
        Self { offsets, sources }
    }
}

impl DstCsr {
    fn build(edges: &[GpuEdge], num_rows: usize) -> Self {
        let mut degree = vec![0_u32; num_rows];
        for e in edges {
            degree[e.u as usize] += 1;
        }
        let mut dst_rows = Vec::new();
        let mut offsets = Vec::new();
        let mut row_to_idx = vec![NO_ROW; num_rows];
        offsets.push(0_u32);
        for (u, &deg) in degree.iter().enumerate() {
            if deg > 0 {
                let idx = u32::try_from(dst_rows.len()).expect("fewer than 2^32 dst rows");
                row_to_idx[u] = idx;
                dst_rows.push(u32::try_from(u).expect("fewer than 2^32 rows"));
                offsets.push(offsets.last().copied().unwrap_or(0) + deg);
            }
        }
        let mut cursor = offsets[..dst_rows.len()].to_vec();
        let mut sources = vec![0_u32; edges.len()];
        for e in edges {
            let idx = row_to_idx[e.u as usize] as usize;
            let at = cursor[idx] as usize;
            sources[at] = e.v;
            cursor[idx] += 1;
        }
        Self {
            dst_rows,
            offsets,
            sources,
        }
    }
}

/// Maps binary relation rows into `GpuEdge { u: dst_or_p, v: src_or_q }` positions in `row_pos`.
///
/// When `require_u_covered` is `true` (`Copy` and `Load`), an edge whose `v` fits `row_pos`
/// but whose destination `u` does NOT fit `row_pos` returns `None` (triggering CPU fallback)
/// so no derived tuple can ever be dropped.
fn map_directed_edges(
    rows: &Rows,
    swap: bool,
    row_pos: &Positions,
    require_u_covered: bool,
) -> Option<Vec<GpuEdge>> {
    let (u_col, v_col) = if swap { (1, 0) } else { (0, 1) };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.each(0..rows.len()) {
        let Some(v) = row_pos.position(row[v_col]) else {
            continue;
        };
        let Some(u) = row_pos.position(row[u_col]) else {
            if require_u_covered {
                return None;
            }
            continue;
        };
        out.push(GpuEdge { u, v });
    }
    Some(out)
}

/// Unpacks a row-major `u32` bit matrix into exact deduplicated 2-column [`Rows`] in
/// parallel, transposing `(row, col)` back to `(col, row)` when `transposed` is set.
fn unpack_matrix_rows(
    full: &[u32],
    num_rows: usize,
    stride: usize,
    transposed: bool,
    row_pos: &Positions,
    col_pos: &Positions,
) -> Rows {
    let chunk_rows = (num_rows / (rayon::current_num_threads().max(1) * 4)).max(64);
    let ranges: Vec<Range<usize>> = (0..num_rows)
        .step_by(chunk_rows)
        .map(|start| start..(start + chunk_rows).min(num_rows))
        .collect();

    let counts: Vec<usize> = ranges
        .par_iter()
        .map(|range| {
            let words = &full[range.start * stride..range.end * stride];
            words.iter().map(|&w| w.count_ones() as usize).sum()
        })
        .collect();
    let total: usize = counts.iter().sum();
    let mut numbers = vec![0_u32; total * 2];

    let mut slices = Vec::with_capacity(ranges.len());
    let mut rest = numbers.as_mut_slice();
    for &count in &counts {
        let (part, after) = rest.split_at_mut(count * 2);
        slices.push(part);
        rest = after;
    }

    ranges
        .into_par_iter()
        .zip(slices.into_par_iter())
        .for_each(|(range, out)| {
            let mut next = 0;
            for r in range {
                let r_num = row_pos.number(u32::try_from(r).expect("fewer than 2^32 rows"));
                let row_words = &full[r * stride..(r + 1) * stride];
                for (w_idx, &word) in row_words.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let b = bits.trailing_zeros();
                        bits &= bits - 1;
                        let c = u32::try_from(w_idx * 32).expect("fewer than 2^32 cols") + b;
                        let c_num = col_pos.number(c);
                        if transposed {
                            out[next] = c_num;
                            out[next + 1] = r_num;
                        } else {
                            out[next] = r_num;
                            out[next + 1] = c_num;
                        }
                        next += 2;
                    }
                }
            }
        });

    Rows::from_numbers(2, numbers, total)
}

/// Unpacks a `u32` visited bitset into exact deduplicated 1-column [`Rows`] in parallel.
fn unpack_unary_bits(visited: &[u32], num_nodes: usize, pos: &Positions) -> Rows {
    let chunk_words = (visited.len() / (rayon::current_num_threads().max(1) * 4)).max(256);
    let ranges: Vec<Range<usize>> = (0..visited.len())
        .step_by(chunk_words)
        .map(|start| start..(start + chunk_words).min(visited.len()))
        .collect();

    let counts: Vec<usize> = ranges
        .par_iter()
        .map(|range| {
            visited[range.clone()]
                .iter()
                .map(|&w| w.count_ones() as usize)
                .sum()
        })
        .collect();
    let total: usize = counts.iter().sum();
    let mut numbers = vec![0_u32; total];

    let mut slices = Vec::with_capacity(ranges.len());
    let mut rest = numbers.as_mut_slice();
    for &count in &counts {
        let (part, after) = rest.split_at_mut(count);
        slices.push(part);
        rest = after;
    }

    ranges
        .into_par_iter()
        .zip(slices.into_par_iter())
        .for_each(|(range, out)| {
            let mut next = 0;
            for w_idx in range {
                let mut bits = visited[w_idx];
                while bits != 0 {
                    let b = bits.trailing_zeros();
                    bits &= bits - 1;
                    let idx = w_idx * 32 + b as usize;
                    if idx < num_nodes {
                        out[next] = pos.number(u32::try_from(idx).expect("fewer than 2^32 nodes"));
                        next += 1;
                    }
                }
            }
        });

    Rows::from_numbers(1, numbers, total)
}

/// Packs non-zero `(u, counts[u])` (or `(counts[u], u)`) pairs in parallel into a dense
/// width-2 [`Rows`] buffer.
fn pack_key_count_rows(counts: &[u32], key_first: bool) -> Rows {
    let chunk = 65_536;
    let ranges: Vec<Range<usize>> = (0..counts.len())
        .step_by(chunk)
        .map(|start| start..(start + chunk).min(counts.len()))
        .collect();
    let chunk_totals: Vec<usize> = ranges
        .par_iter()
        .map(|range| counts[range.clone()].iter().filter(|&&c| c != 0).count())
        .collect();
    let total: usize = chunk_totals.iter().sum();
    let mut numbers = vec![0_u32; total * 2];

    let mut slices = Vec::with_capacity(ranges.len());
    let mut rest = numbers.as_mut_slice();
    for &count in &chunk_totals {
        let (part, after) = rest.split_at_mut(count * 2);
        slices.push(part);
        rest = after;
    }

    ranges
        .into_par_iter()
        .zip(slices.into_par_iter())
        .for_each(|(range, out)| {
            let mut next = 0;
            for u in range {
                let c = counts[u];
                if c != 0 {
                    let key = u32::try_from(u).expect("fewer than 2^32 nodes");
                    if key_first {
                        out[next] = key;
                        out[next + 1] = c;
                    } else {
                        out[next] = c;
                        out[next + 1] = key;
                    }
                    next += 2;
                }
            }
        });

    Rows::from_numbers(2, numbers, total)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use crate::{
        DatafoxEnvironment, FactTuple, GpuAccelerator, InMemoryStorage, NumberedFactsBuilder,
        Value, evaluate, evaluate_in, parse_program,
    };

    fn gpu_env() -> (Arc<GpuAccelerator>, DatafoxEnvironment) {
        let gpu = Arc::new(
            GpuAccelerator::new()
                .expect("GPU adapter available")
                .with_min_work(0, 0),
        );
        let env = DatafoxEnvironment::builder()
            .with_gpu(Arc::clone(&gpu))
            .build();
        (gpu, env)
    }

    fn sorted_tuples(derived: &crate::Derived, pred: &str) -> BTreeSet<FactTuple> {
        derived.tuples(pred).iter().cloned().collect()
    }

    fn assert_cpu_gpu_parity(
        program_src: &str,
        store: &InMemoryStorage,
        preds: &[&str],
        expect_dispatched: usize,
    ) {
        let program = parse_program(program_src).expect("valid program");
        let cpu = evaluate(&program, store, None).expect("cpu evaluate");
        let (gpu_acc, env) = gpu_env();
        let gpu = evaluate_in(&env, &program, store, None).expect("gpu evaluate");
        assert_eq!(
            gpu_acc.dispatched_strata(),
            expect_dispatched,
            "unexpected GPU dispatch count for program:\n{program_src}"
        );
        for pred in preds {
            assert_eq!(
                sorted_tuples(&gpu, pred),
                sorted_tuples(&cpu, pred),
                "CPU vs GPU mismatch for predicate `{pred}`"
            );
        }
    }

    #[test]
    fn gpu_started_in_background_matches_cpu() {
        let edges: Vec<_> = (0..60_i64)
            .map(|i| vec![Value::integer(i), Value::integer((i * 7 + 1) % 60)])
            .collect();
        let store = InMemoryStorage::from_facts([("edge".to_string(), edges)]);
        let program =
            parse_program("path(X, Y) :- edge(X, Y).\npath(X, Z) :- path(X, Y), edge(Y, Z).")
                .expect("valid program");
        let cpu = evaluate(&program, &store, None).expect("cpu evaluate");
        let gpu = Arc::new(GpuAccelerator::start().with_min_work(0, 0));
        let env = DatafoxEnvironment::builder()
            .with_gpu(Arc::clone(&gpu))
            .build();
        let derived = evaluate_in(&env, &program, &store, None).expect("gpu evaluate");
        assert_eq!(gpu.dispatched_strata(), 1);
        assert!(!gpu.device_name().is_empty());
        assert_eq!(sorted_tuples(&derived, "path"), sorted_tuples(&cpu, "path"));
    }

    #[test]
    fn gpu_tc_left_and_right_recursive_parity() {
        let mut edges = Vec::new();
        for i in 0..40_i64 {
            edges.push(vec![Value::integer(i), Value::integer((i + 1) % 40)]);
            if i % 3 == 0 {
                edges.push(vec![Value::integer(i), Value::integer((i + 7) % 40)]);
            }
        }
        let store = InMemoryStorage::from_facts([("edge".to_string(), edges)]);

        // Left-recursive (transposed column-0 carry)
        assert_cpu_gpu_parity(
            "path(X, Y) :- edge(X, Y).\npath(X, Z) :- path(X, Y), edge(Y, Z).",
            &store,
            &["path"],
            1,
        );
        // Right-recursive (normal column-1 carry)
        assert_cpu_gpu_parity(
            "path(X, Y) :- edge(X, Y).\npath(X, Z) :- edge(X, Y), path(Y, Z).",
            &store,
            &["path"],
            1,
        );
    }

    #[test]
    fn gpu_andersen_points_to_parity() {
        let mut addr = Vec::new();
        let mut assign = Vec::new();
        let mut load = Vec::new();
        let mut store_edges = Vec::new();
        for i in 0..80_i64 {
            if i % 5 == 0 {
                addr.push(vec![Value::integer(i), Value::integer((i + 3) % 80)]);
            }
            assign.push(vec![Value::integer((i + 1) % 80), Value::integer(i)]);
            if i % 4 == 0 {
                load.push(vec![Value::integer((i + 9) % 80), Value::integer(i)]);
            }
            if i % 6 == 0 {
                store_edges.push(vec![Value::integer(i), Value::integer((i + 11) % 80)]);
            }
        }
        let store = InMemoryStorage::from_facts([
            ("addressOf".to_string(), addr),
            ("assign".to_string(), assign),
            ("load".to_string(), load),
            ("store".to_string(), store_edges),
        ]);
        assert_cpu_gpu_parity(
            "pointsTo(P, A) :- addressOf(P, A).\n\
             pointsTo(P, A) :- assign(P, Q), pointsTo(Q, A).\n\
             pointsTo(P, A) :- load(P, Q), pointsTo(Q, R), pointsTo(R, A).\n\
             pointsTo(R, A) :- store(P, Q), pointsTo(P, R), pointsTo(Q, A).",
            &store,
            &["pointsTo"],
            1,
        );
    }

    #[test]
    fn gpu_wide_matrix_stride_over_4096_cols() {
        // Exercises multi-chunk `out_base` / `mask_base` loops in `matrix_or_load` & `matrix_or_store`
        // when `num_cols > 4096` (stride_u32 > 128).
        let n = 4_200_i64;
        let mut addr = Vec::new();
        for i in 0..n {
            addr.push(vec![Value::integer(i), Value::integer(i)]);
        }
        let assign = vec![
            vec![Value::integer(0), Value::integer(4_199)],
            vec![Value::integer(1), Value::integer(0)],
        ];
        let load = vec![
            vec![Value::integer(2), Value::integer(1)],
            vec![Value::integer(3), Value::integer(2)],
        ];
        let store_edges = vec![vec![Value::integer(1), Value::integer(3)]];

        let store = InMemoryStorage::from_facts([
            ("addressOf".to_string(), addr),
            ("assign".to_string(), assign),
            ("load".to_string(), load),
            ("store".to_string(), store_edges),
        ]);
        assert_cpu_gpu_parity(
            "pointsTo(P, A) :- addressOf(P, A).\n\
             pointsTo(P, A) :- assign(P, Q), pointsTo(Q, A).\n\
             pointsTo(P, A) :- load(P, Q), pointsTo(Q, R), pointsTo(R, A).\n\
             pointsTo(R, A) :- store(P, Q), pointsTo(P, R), pointsTo(Q, A).",
            &store,
            &["pointsTo"],
            1,
        );
    }

    #[test]
    fn gpu_wide_random_points_to_with_sparse_deltas_parity() {
        // Rows of more than one chunk (4,200 objects), grown over many rounds by a few bits
        // each: the load kernel's workgroup accumulator and the commit's sparse deltas.
        let n = 4_200_u64;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            i64::try_from(seed % bound).expect("small")
        };
        let pair = |a: i64, b: i64| vec![Value::integer(a), Value::integer(b)];
        let addr: Vec<_> = (0..n as i64).map(|i| pair(i, i)).collect();
        let assign: Vec<_> = (0..2_500).map(|_| pair(next(n), next(n))).collect();
        let load: Vec<_> = (0..300).map(|_| pair(next(n), next(n))).collect();
        let store_edges: Vec<_> = (0..300).map(|_| pair(next(n), next(n))).collect();
        let store = InMemoryStorage::from_facts([
            ("addressOf".to_string(), addr),
            ("assign".to_string(), assign),
            ("load".to_string(), load),
            ("store".to_string(), store_edges),
        ]);
        assert_cpu_gpu_parity(
            "pointsTo(P, A) :- addressOf(P, A).\n\
             pointsTo(P, A) :- assign(P, Q), pointsTo(Q, A).\n\
             pointsTo(P, A) :- load(P, Q), pointsTo(Q, R), pointsTo(R, A).\n\
             pointsTo(R, A) :- store(P, Q), pointsTo(P, R), pointsTo(Q, A).",
            &store,
            &["pointsTo"],
            1,
        );
    }

    #[test]
    fn gpu_frontier_reach_and_unreachable_mixed_strata() {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        for i in 0..100_i64 {
            nodes.push(vec![Value::integer(i)]);
            if i < 60 {
                edges.push(vec![Value::integer(i), Value::integer((i + 1) % 60)]);
            }
            if i % 7 == 0 && i + 13 < 90 {
                edges.push(vec![Value::integer(i), Value::integer(i + 13)]);
            }
        }
        let store = InMemoryStorage::from_facts([
            ("node".to_string(), nodes),
            ("source".to_string(), vec![vec![Value::integer(0)]]),
            ("edge".to_string(), edges),
        ]);
        assert_cpu_gpu_parity(
            "reach(X) :- source(X).\n\
             reach(Y) :- reach(X), edge(X, Y).\n\
             unreachable(X) :- node(X), !reach(X).",
            &store,
            &["reach", "unreachable"],
            1,
        );
    }

    #[test]
    fn gpu_string_domain_compact_positions_parity() {
        let mut builder = NumberedFactsBuilder::new();
        let names: Vec<_> = (0..12).map(|i| builder.str(&format!("node_{i}"))).collect();
        for i in 0..12 {
            builder.push("edge", &[names[i], names[(i + 1) % 12]]);
        }
        builder.push("source", &[names[0]]);
        let store = InMemoryStorage::from_numbered(builder.finish());
        let program = parse_program(
            "reach(X) :- source(X).\n\
             reach(Y) :- reach(X), edge(X, Y).\n\
             path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).",
        )
        .expect("program");
        let cpu = evaluate(&program, &store, None).expect("cpu");
        let (gpu_acc, env) = gpu_env();
        let gpu = evaluate_in(&env, &program, &store, None).expect("gpu");
        assert_eq!(gpu_acc.dispatched_strata(), 2);
        assert_eq!(sorted_tuples(&gpu, "reach"), sorted_tuples(&cpu, "reach"));
        assert_eq!(sorted_tuples(&gpu, "path"), sorted_tuples(&cpu, "path"));
    }

    #[test]
    fn gpu_program_with_ground_stratum_facts_parity() {
        let store = InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
                vec![Value::integer(3), Value::integer(4)],
            ],
        )]);
        assert_cpu_gpu_parity(
            "path(0, 1).\n\
             path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).",
            &store,
            &["path"],
            1,
        );
    }

    #[test]
    fn gpu_derived_edges_and_swapped_columns_parity() {
        let mut edges = Vec::new();
        for i in 0..25_i64 {
            edges.push(vec![Value::integer(i), Value::integer((i + 1) % 25)]);
        }
        let store = InMemoryStorage::from_facts([
            ("raw".to_string(), edges),
            ("seed".to_string(), vec![vec![Value::integer(0)]]),
        ]);
        // Derived lower-stratum `rev(B, A)` + swapped edge orientation `rev(Y, X)` in both
        // frontier reach and matrix TC.
        assert_cpu_gpu_parity(
            "rev(B, A) :- raw(A, B).\n\
             reach(X) :- seed(X).\n\
             reach(Y) :- reach(X), rev(Y, X).\n\
             tc(X, Y) :- raw(X, Y).\n\
             tc(X, Z) :- rev(Z, Y), tc(X, Y).",
            &store,
            &["rev", "reach", "tc"],
            2,
        );
    }

    #[test]
    fn gpu_bilinear_same_generation_and_dag_parity() {
        // 1. Binary tree same-generation (depth 6, 127 nodes)
        let mut parent = Vec::new();
        for p in 0..63_i64 {
            parent.push(vec![Value::integer(p), Value::integer(2 * p + 1)]);
            parent.push(vec![Value::integer(p), Value::integer(2 * p + 2)]);
        }
        let tree = InMemoryStorage::from_facts([("parent".to_string(), parent)]);
        assert_cpu_gpu_parity(
            "sg(X, Y) :- parent(P, X), parent(P, Y), X != Y.\n\
             sg(X, Y) :- parent(A, X), sg(A, B), parent(B, Y).",
            &tree,
            &["sg"],
            1,
        );

        // 2. General multi-parent cyclic graph + mixed Copy and Bilinear rules in one stratum
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut copy = Vec::new();
        for i in 0..32_i64 {
            left.push(vec![Value::integer(i), Value::integer((i + 1) % 32)]);
            left.push(vec![Value::integer(i), Value::integer((i + 5) % 32)]);
            right.push(vec![Value::integer((i + 3) % 32), Value::integer(i)]);
            if i % 4 == 0 {
                copy.push(vec![Value::integer((i + 7) % 32), Value::integer(i)]);
            }
        }
        let dag = InMemoryStorage::from_facts([
            (
                "seed".to_string(),
                vec![vec![Value::integer(0), Value::integer(1)]],
            ),
            ("left".to_string(), left),
            ("right".to_string(), right),
            ("copy".to_string(), copy),
        ]);
        assert_cpu_gpu_parity(
            "rel(X, Y) :- seed(X, Y).\n\
             rel(X, Y) :- left(X, A), rel(A, B), right(B, Y).\n\
             rel(X, Y) :- copy(X, A), rel(A, Y).",
            &dag,
            &["rel"],
            1,
        );
    }

    #[test]
    fn gpu_frontier_csr_cache_reuse_parity() {
        let mut edges = Vec::new();
        for i in 0..200_i64 {
            edges.push(vec![Value::integer(i), Value::integer((i + 1) % 200)]);
            if i % 3 == 0 {
                edges.push(vec![Value::integer(i), Value::integer((i + 17) % 200)]);
            }
        }
        let store = InMemoryStorage::from_facts([
            ("seed".to_string(), vec![vec![Value::integer(0)]]),
            ("edge".to_string(), edges),
        ]);
        let program = parse_program(
            "reach(X) :- seed(X).\n\
             reach(Y) :- reach(X), edge(X, Y).",
        )
        .expect("program");
        let cpu = evaluate(&program, &store, None).expect("cpu");
        let (gpu_acc, env) = gpu_env();
        let first = evaluate_in(&env, &program, &store, None).expect("first gpu");
        let second = evaluate_in(&env, &program, &store, None).expect("second gpu");
        assert_eq!(gpu_acc.dispatched_strata(), 2);
        assert_eq!(
            gpu_acc.frontier_cache.lock().expect("cache").len(),
            1,
            "second evaluation should reuse the cached GPU CSR buffer"
        );
        assert_eq!(sorted_tuples(&first, "reach"), sorted_tuples(&cpu, "reach"));
        assert_eq!(
            sorted_tuples(&second, "reach"),
            sorted_tuples(&cpu, "reach")
        );
    }

    #[test]
    fn gpu_falls_back_cleanly_for_unsupported_strata() {
        let store = InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(0), Value::integer(1)],
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
            ],
        )]);
        // Ternary recursive relation falls back cleanly to CPU.
        assert_cpu_gpu_parity(
            "tri(X, Y, Z) :- edge(X, Y), edge(Y, Z).\n\
             tri(X, Y, W) :- tri(X, Y, Z), edge(Z, W).",
            &store,
            &["tri"],
            0,
        );
    }

    #[test]
    fn gpu_count_distinct_aggregate_and_high_degree_overflow_parity() {
        let mut edges = Vec::new();
        // Low-degree nodes with duplicate edges (tests deduplication on GPU)
        for u in 0..50_i64 {
            for k in 0..4_i64 {
                edges.push(vec![Value::integer(u), Value::integer((u + k) % 20)]);
                if k % 2 == 0 {
                    edges.push(vec![Value::integer(u), Value::integer((u + k) % 20)]);
                }
            }
        }
        // High-degree hub (degree 120 > 64, 70 distinct targets — tests overflow CPU fixup)
        for k in 0..120_i64 {
            edges.push(vec![Value::integer(55), Value::integer(k % 70)]);
        }
        // Isolated gap nodes (50..55 have degree 0 and must be omitted)
        let store = InMemoryStorage::from_facts([("edge".to_string(), edges)]);
        assert_cpu_gpu_parity(
            "outdeg(X, count(Y)) :- edge(X, Y).\n\
             maxout(max(N)) :- outdeg(_, N).",
            &store,
            &["outdeg", "maxout"],
            1,
        );
        // Reversed head columns + swapped edge columns + string values
        let str_edges = vec![
            vec![Value::string("a"), Value::integer(0)],
            vec![Value::string("b"), Value::integer(0)],
            vec![Value::string("a"), Value::integer(0)],
            vec![Value::string("c"), Value::integer(3)],
        ];
        let str_store = InMemoryStorage::from_facts([("tagged".to_string(), str_edges)]);
        assert_cpu_gpu_parity(
            "indeg(count(Tag), Node) :- tagged(Tag, Node).",
            &str_store,
            &["indeg"],
            1,
        );
    }
}
