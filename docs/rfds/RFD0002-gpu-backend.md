# RFD0002 - Optional GPU Backend (`gpu` feature)

- Feature Name: `gpu_backend`
- Status: Implemented
- Author: `leostera`
- Start Date: `2026-12-03`
- Updated: `2026-12-03`
- Discussion PR: `TBD`
- Tracking Issue: `TBD`

## Summary

Add an optional, feature-gated GPU compute backend (`--features gpu`) to `datafox`, built
on `wgpu` in 100% safe Rust (`#![forbid(unsafe_code)]`), that offloads dense semi-naive
fixpoint rounds for eligible `Matrix` pass-through strata (both column-1 and transposed
column-0 carry) and unary `Bits` frontier strata onto the GPU while preserving bit-for-bit
answer parity with the CPU dense evaluator and zero overhead when the feature is disabled.

## Motivation

RFD0001 moved `datafox` onto dense `u32` tables, bitsets, and cache-line-aligned bit
matrices, making multi-core CPU `datafox` 3.7×–23.4× faster than the fastest competing
Datalog engine at size `l` on Apple M1 Ultra. Even with 16–20 CPU cores, however, dense
bit-matrix fixpoints (`tc-random`: 57.6 ms eval; `andersen`: 85.0 ms eval) and large-graph
reachability frontiers (`reach`: 104.8 ms eval) remain memory-bandwidth-bound across
millions of 64-bit word ORs and bitset probes.

Modern GPUs---and especially Apple Silicon unified-memory GPUs (Apple M1 Ultra: 64 GPU
cores, 800 GB/s memory bandwidth, shared CPU/GPU physical memory)---expose an order of
magnitude higher memory bandwidth and thread-level parallelism for regular bitwise loops.

### Ceiling prototype measurements

Before committing to an in-crate design, we built an oracle-verified Metal compute
prototype and measured warm evaluation times (setup + GPU compute, excluding TSV file
loading and one-time device/pipeline init) on `mac_studio` (Apple M1 Ultra, 64 GPU cores):

| Workload (`l`) | CPU `datafox` 16–20T eval | Metal GPU ceiling eval | Speedup vs. CPU | Verified tuples |
|---|---:|---:|---:|---:|
| `tc-random` (2K nodes) | 57.6 ms | **2.03 ms** | **28.4×** | 2,537,886 (exact) |
| `andersen` (40K vars) | 85.0 ms | **24.52 ms** | **3.5×** | 3,848,658 (exact) |
| `reach` (4M nodes, 16M edges) | 104.8 ms | **17.65 ms** *(BFS)* | **~5.9×** *(BFS)* | 3,920,341 (exact) |
| `tc-chain` (2K chain, 2K rounds) | 38.4 ms *(1T)* | **39.84 ms** | **1.0×** | 1,999,000 (exact) |

Three lessons from the spike directly shape this design:

1. **Multi-round command-buffer batching is mandatory.** Syncing CPU and GPU every round
   added 18 ms across 49 Andersen rounds; batching 8 rounds per command buffer cut GPU
   time from 43.5 ms to 19.5–20.0 ms.
2. **Zero-atomic destination-CSR and dirty-row commits eliminate bottlenecks.** Grouping
   copy edges by destination row (`matrix_or_csr`) runs `assign` across 49 rounds in
   1.93 ms with zero atomics on `staged`; dirty-row commit masks (`matrix_commit_dirty`)
   reduce 49 rounds of 40K-row commits to 3.21 ms.
3. **One-time device/pipeline initialization costs 25–45 ms.** GPU acceleration is
   therefore opt-in on `DatafoxEnvironment`, initialized once and reused across
   evaluations, rather than spun up per call.

## Goals

- Embed the GPU backend inside the `datafox` crate behind an opt-in Cargo feature (`gpu`),
  with zero additional dependencies or compile cost when `gpu` is disabled.
- Keep `#![forbid(unsafe_code)]` unconditionally enabled across the entire crate, and keep
  MSRV at Rust 1.88.
- Support cross-platform GPUs (Metal on macOS, Vulkan on Linux/Windows, DX12 on Windows)
  through a single WGSL shader module via `wgpu`.
- Accelerate general Datalog stratum shapes without workload-specific hacks or predicate
  name matching:
  - binary `Matrix` pass-through strata (column-1 carry and transposed column-0 carry)
    with direct copy (`Copy`), indirect read (`Load`), and indirect write (`Store`) rules;
  - unary `Bits` frontier strata (`Frontier`) over binary edge relations.
- Guarantee exact answer-set parity with the CPU dense and value evaluators across all
  unit tests, benchmarks, and randomized Soufflé oracle cases.
- Fall back cleanly and automatically to CPU evaluation for small strata, non-eligible
  rules (builtins, negation, aggregates, arity > 2, mutual recursion across multiple
  predicates), or when no GPU adapter is present.

## Non-goals

- Accelerating string/regex builtins, aggregates, or TSV text parsing on GPU.
- Breaking changes to the existing public API when `gpu` is disabled.
- Requiring Xcode, `xcrun metal`, or platform-specific SDKs at build time.
- GPU-resident persistent stores across separate `InMemoryStorage` lifetimes (deferred to
  a follow-up RFD if profiling shows upload cost dominates warm multi-query workloads).

## Guide-level explanation

Enable the `gpu` feature in `Cargo.toml`:

```toml
[dependencies]
datafox = { version = "0.3", features = ["gpu"] }
```

Create a `GpuAccelerator` once (or use `try_with_gpu()` on `DatafoxEnvironmentBuilder`)
and reuse the environment across evaluations:

```rust
use std::sync::Arc;
use datafox::{
    DatafoxEnvironment, GpuAccelerator, InMemoryStorage, PlanningCache, evaluate_in,
    parse_program,
};

let gpu = Arc::new(GpuAccelerator::new()?);
let env = DatafoxEnvironment::builder()
    .with_planning_cache(PlanningCache::unbounded())
    .with_gpu(gpu)
    .build();

let derived = evaluate_in(&env, &program, &storage, None)?;
```

Nothing changes in the Datalog language, `FactStore`, `Derived`, or `Layered`. Inside
`evaluate_in`, eligible recursive strata whose work justifies GPU dispatch execute their
fixpoint rounds on the GPU and write their derived tuples back into the stratum's dense
`Table`; every other stratum runs on CPU as before.

### Diagram

```mermaid
flowchart TD
  A[Stratified CompiledProgram + NumberedFacts] --> B{GpuAccelerator attached?}
  B -- No --> C[CPU dense evaluator]
  B -- Yes --> D[Run non-recursive base rules on CPU]
  D --> E{Recursive stratum GPU-eligible & above threshold?}
  E -- No --> C
  E -- Yes --> F{Stratum shape}
  F -- Binary Matrix pass-through --> G[Upload CSR/edges + initial Matrix]
  G --> H[Batched WGSL rounds: copy/load/store -> commit -> masks]
  H --> I[Read back Matrix full bits -> Table]
  F -- Unary Bits frontier --> J[Upload CSR + initial frontier]
  J --> K[WGSL reach_step rounds until frontier empty]
  K --> L[Read back visited bitset -> Table]
```

## Reference-level explanation

### Architecture and boundaries

- `src/gpu.wgsl`: self-contained WGSL compute shader module compiled once at
  `GpuAccelerator::new()` time into reusable `wgpu::ComputePipeline` objects.
- `src/gpu.rs` (`#[cfg(feature = "gpu")]`):
  - `GpuAccelerator`: holds `wgpu::Device`, `wgpu::Queue`, adapter info (`device_name()`),
    and precompiled compute pipelines (`Send + Sync`, wrapped in `Arc` inside
    `DatafoxEnvironment`).
  - `GpuStratumPlan`: syntactic analyzer inspecting a single-predicate recursive stratum
    over dense tables and lowering eligible rules into:
    - `MatrixPlan { head, transposed, rows, cols, rules: Vec<GpuMatrixRule> }` where each
      `GpuMatrixRule` is `Copy`, `Load`, or `Store` referencing any store or lower-stratum
      binary relation (handling either column orientation `(0, 1)` or `(1, 0)`).
    - `FrontierPlan { head, positions, edge_sources: Vec<(RelationRef, bool)> }` for
      unary recursive reachability over one or more binary relations.
  - Dispatch threshold guards:
    - Matrix strata dispatch to GPU when `num_rows * stride_u32 >= DEFAULT_MIN_MATRIX_WORDS`
      (`16_384` `u32` words, i.e. 64 KiB), fit device storage buffer limits, and (for
      `Copy`-only strata when `min_matrix_words > 0`) have branching (`max_in_degree > 1`
      and `total_edges > num_rows`) so degree-1 sequential chains stay on CPU.
    - Frontier strata default to `DEFAULT_MIN_FRONTIER_EDGES = usize::MAX` (opt-in via
      `with_min_work`), because building and uploading a fresh CSR into `wgpu` per
      evaluation costs more than multi-core CPU BFS on single-shot queries.
  - All WGSL kernels iterate in chunks of 128 words (`WG_SIZE = 128`) so arbitrary matrix
    widths (`stride > 128`) are handled soundly without silent truncation. `changed` and
    `dirty` use one `u32` per row so `matrix_commit_dirty` clears both inline with
    disjoint row ownership (eliminating separate clear passes), and `Load` + `Store`
    dispatches share a single compute pass.
- `src/client.rs`: adds `#[cfg(feature = "gpu")] gpu: Option<Arc<GpuAccelerator>>` on
  `DatafoxEnvironment`, plus `DatafoxEnvironmentBuilder::with_gpu` and `try_with_gpu`
  (and `DatafoxEnvironment::gpu()`).
- `src/dense.rs`: passes `environment.gpu()` into `Evaluation` and checks
  `gpu::try_run_stratum` after seeding base rules of a recursive stratum.
- `src/table.rs`: exposes narrow `pub(crate)` helpers on `Positions`, `Bits`, `Matrix`,
  and `Table` to inspect codecs/rows and install GPU-derived `Matrix` or `Bits` results
  cleanly while maintaining all `Table` invariants (`rows`, `bits`/`matrix`, `hashed`).
- `src/error.rs`: adds `#[cfg(feature = "gpu")] Error::Gpu(String)` for device/adapter
  initialization errors (runtime evaluation never fails on missing GPU; if GPU dispatch is
  ineligible or exceeds device buffer limits, it falls back to CPU).

### Data model and interfaces

Public API additions (all behind `#[cfg(feature = "gpu")]`):

```rust
pub struct GpuAccelerator { /* wgpu Device, Queue, pipelines */ }

impl GpuAccelerator {
    /// Initializes the default high-performance GPU adapter and compiles compute pipelines.
    pub fn new() -> Result<Self>;
    /// Human-readable name of the active GPU adapter (e.g. "Apple M1 Ultra").
    pub fn device_name(&self) -> &str;
}

impl DatafoxEnvironmentBuilder {
    pub fn with_gpu(self, gpu: Arc<GpuAccelerator>) -> Self;
    pub fn try_with_gpu(self) -> Result<Self>;
}
```

### Syntactic recognition of GPU-eligible strata

Let $S$ be a recursive stratum deriving a single predicate $H$:

1. **Binary Matrix stratum ($\arity(H) = 2$):**
   - Every recursive rule $r$ in $S$ has no negation, no builtins, no aggregates, and a
     projected binary head $H(t_0, t_1)$ where $t_0, t_1$ are distinct variables.
   - All recursive rules in $S$ agree on a single carried column $c \in \{0, 1\}$:
     - $c = 1$ (`transposed = false`): $t_1 = A$ occurs once in the body as $H(\text{src}, A)$.
     - $c = 0$ (`transposed = true`): $t_0 = A$ occurs once in the body as $H(A, \text{src})$
       (evaluated identically on $H^T$ and transposed back when populating `Table`).
   - Removing the carried atom $H(\text{src}, A)$ (or $H(A, \text{src})$) leaves either:
     - **Copy:** one non-recursive binary atom $E(a, b)$ binding `(dst, src)` (in either
       argument order);
     - **Load:** one non-recursive binary atom $E(a, b)$ binding `(dst, mid)` and one
       recursive atom $H(\text{mid}, \text{src})$ (or $H(\text{src}, \text{mid})$ if
       transposed);
     - **Store:** one non-recursive binary atom $E(a, b)$ binding `(p, q)` and one
       recursive atom $H(p, \text{dst})$ where $\text{src} = q$ (analogously when
       transposed).
   - Both columns of $H$ have known finite `Positions` codecs (`Below` or `Compact`), and
     the total GPU buffer requirement fits within the device's `max_storage_buffer_binding_size`.
2. **Unary Frontier stratum ($\arity(H) = 1$):**
   - $H$ has `Bits` (or `PlannedBits::Bits`) with a single `Positions` codec.
   - Every recursive rule has no negation, no builtins, no aggregates, projected head
     $H(y)$, and exactly two positive atoms: $H(x)$ and one non-recursive binary atom
     $E(x, y)$ (or $E(y, x)$) with $x \neq y$.

### Lifecycle and failure semantics

- `GpuAccelerator::new()` requests a high-performance `wgpu::Adapter` and compiles the
  WGSL module once. If no GPU is available, it returns `Err(Error::Gpu(...))`.
- During `evaluate_in`, if a stratum exceeds device buffer limits, has an ineligible rule,
  or sits below the size threshold, evaluation falls back transparently to CPU.
- Non-recursive seed rules always execute on CPU first so arbitrary base joins,
  constants, negations, and builtins work identically; if round 0 derives zero seed
  tuples, the GPU is never invoked.
- When GPU execution completes, `Table` is populated with the exact derived tuples in
  deterministic position order and marked complete (no stale `delta` or `planned` state).

### Invariants

- **Exact answer parity:** For every program and store, `evaluate_in` with GPU enabled
  produces the exact same set of tuples for every derived predicate as CPU `evaluate`.
- **Zero `unsafe`:** `#![forbid(unsafe_code)]` remains active in `src/lib.rs` with both
  default features and `--features gpu`.
- **General `stride` soundness:** WGSL `load` and `store` kernels chunk arbitrary matrix
  widths (`stride > 128`), never silently dropping bits past column 4,096.
- **No silent partial writes:** GPU staging/commit uses disjoint row ownership in
  `matrix_commit_dirty` and relaxed atomics on `staged` / `visited`, with explicit
  compute-pass barriers between stages.

### Compatibility and migration

Fully backwards-compatible. Default features are unchanged; all new types and builder
methods are behind `#[cfg(feature = "gpu")]`.

### Rollout and validation

1. Add optional `wgpu`, `pollster`, `bytemuck` under `[features] gpu` in `Cargo.toml`.
2. Implement `src/gpu.wgsl` and `src/gpu.rs`, wire into `DatafoxEnvironment` and
   `dense.rs`.
3. Add unit/integration tests under `#[cfg(feature = "gpu")]` verifying CPU vs. GPU
   answer-set parity across:
   - right-recursive and left-recursive transitive closure (`Copy` normal & transposed),
   - Andersen's points-to (`Copy` + `Load` + `Store`),
   - wide matrices with `stride > 128` (> 4,096 columns),
   - unary reachability with single and multiple edge relations (`Frontier`),
   - dictionary-numbered string domains (`Positions::Compact`),
   - mixed GPU + CPU strata (e.g. `unreachable`: GPU `reach` followed by CPU negation),
   - fallback on unsupported rules (builtins/negation/aggregates).
4. Run full CI/release gates for both default features and `--features gpu` (including
   MSRV Rust 1.88 and stable clippy).
5. Run `oracle --cases 2000` with GPU forced on (`DATAFOX_GPU=1` / low threshold test
   mode) against Soufflé 2.5 to verify 0 disagreements on random programs.
6. Run A/B benchmarks on `mac_studio` (Apple M1 Ultra) comparing CPU 20T vs. `wgpu`
   GPU in a warm `DatafoxEnvironment` (`bench-gpu --size l --runs 3`):

| Workload (`l`) | 20T CPU `datafox` eval | `wgpu` GPU `datafox` eval | Speedup | Parity |
|---|---:|---:|---:|---|
| `tc-random` (2.54M tuples) | 62.75 ms | **9.05 ms** | **6.93×** | Exact |
| `andersen` (3.85M tuples) | 86.44 ms | **42.71 ms** | **2.02×** | Exact |
| `tc-chain`, `reach`, `sg`, `unreachable`, `degrees`, `code` | CPU fallback | 1.0× (no regression) | 1.0× | Exact |

   *(Warm `GpuAccelerator::new()` init on Apple M1 Ultra: ~54 ms one-time per environment.
   Differential oracle: 2,000 / 2,000 random Datalog programs with `DATAFOX_GPU=force`
   matched Soufflé 2.5 with 0 differences.)*

## Drawbacks

- Enabling `--features gpu` pulls in `wgpu` (larger compile time and binary size when
  opted in; zero impact on default builds).
- `wgpu` adds a thin validation/submission layer compared to raw Metal (`objc2-metal`),
  and requires explicit staging buffer readback (`MAP_READ`) rather than direct
  `MTLResourceStorageModeShared` pointer aliasing (costing ~1–3 ms per readback on
  unified memory).
- Cold process startup pays ~25–45 ms for `wgpu` adapter + pipeline creation; only warm
  environments amortize this cost.

## Rationale and alternatives

### Proposed design

`wgpu` + WGSL behind `--features gpu` preserves `#![forbid(unsafe_code)]`, works across
macOS Metal, Linux/Windows Vulkan, and Windows DX12 with zero platform SDK requirements
at build time, and compiles cleanly on MSRV 1.88.

### Alternatives considered

- **Raw `objc2-metal` / C++ FFI:** Saves ~1–3 ms of `MAP_READ` copy on Apple Silicon
  unified memory, but is macOS-only and requires `unsafe` FFI (violating
  `#![forbid(unsafe_code)]`). If profiling shows `wgpu`'s `MAP_READ` overhead matters on
  macOS, a platform-specific Metal path can later be evaluated as an internal backend
  behind a separate crate.
- **Separate `datafox-gpu` crate:** Avoids feature flags in `Cargo.toml`, but requires
  exposing unstable internal table/plan representations (`Positions`, `Matrix`, `Body`,
  `Stratum`) as public API. Embedding behind `--features gpu` keeps internals private and
  clean.

## Prior art

- **GDatalog / GPU Relational Algebra** (Shovon et al., USENIX ATC 2023; Sun et al.,
  2025): iterative joins and deduplication on CUDA GPUs.
- **SuiteSparse:GraphBLAS** (Davis, ACM TOMS 2019): expressing graph algorithms as sparse
  matrix operations over semirings.
- **RFD0001** (`docs/rfds/RFD0001-evaluation-on-dense-numbers.md`): dense numbering,
  `Matrix`, `Bits`, and pass-through `Row` steps in `datafox`.
