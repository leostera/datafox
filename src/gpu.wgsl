// General semi-naive dense Datalog compute shaders for datafox (RFD0002).
//
// Conventions:
// - Every 1D dispatch uses a 2D workgroup grid (wg_id.y * num_wg.x + wg_id.x)
//   so grids safely exceed WebGPU's 65,535 workgroups-per-dimension limit.
// - Workgroup size is 128 threads across all kernels.
// - Matrix kernels iterate in 128-word chunks so arbitrary matrix strides (> 4096 bits)
//   are evaluated without silent truncation.
// - `changed` and `dirty` are 1 `u32` flag per row so `matrix_commit_dirty` clears both
//   inline with disjoint row ownership, eliminating separate clear passes and bit-packed
//   atomic contention.
// - All control flow around workgroupBarrier() is statically uniform via
//   workgroupUniformLoad(), and no subgroup extensions are required.

const WG_SIZE: u32 = 128u;
const NO_ROW: u32 = 0xFFFFFFFFu;

struct Edge {
    u: u32,
    v: u32,
}

// The most words of chunk bits a row has: rows of up to 8 * 32 chunks of `WG_SIZE` words.
const MAX_CHUNK_WORDS: u32 = 8u;

// A row's sparse delta length when it has none: it's read whole.
const SPARSE_DENSE: u32 = 0xffffffffu;
// A row's delta is kept sparse while at most this fraction of its words are nonzero.
const SPARSE_FRACTION: u32 = 8u;

struct MatrixParams {
    num_rows: u32,
    num_cols: u32,
    stride: u32,
    num_items: u32,
    // A row's chunks of `WG_SIZE` words, and the words of `delta_chunks` a row has: a bit
    // for each chunk, set when that chunk of the row's delta has a bit, so kernels skip
    // reading empty ones.
    num_chunks: u32,
    chunk_words: u32,
    // The (word, bits) pairs `sparse` holds a round.
    sparse_capacity: u32,
    _pad2: u32,
}

// ---------------------------------------------------------------------------
// 1. Copy rule (zero atomics on `staged`):
//    For each destination row u in dst_rows[gid], OR delta[v] for all
//    sources v in sources[offsets[gid]..offsets[gid + 1]] where changed[v] != 0.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> csr_dst_rows: array<u32>;
@group(0) @binding(1) var<storage, read> csr_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> csr_sources: array<u32>;
@group(0) @binding(3) var<storage, read> csr_delta: array<u32>;
@group(0) @binding(4) var<storage, read> csr_changed: array<u32>;
@group(0) @binding(5) var<storage, read_write> csr_staged: array<u32>;
@group(0) @binding(6) var<storage, read_write> csr_dirty: array<u32>;
@group(0) @binding(7) var<uniform> csr_params: MatrixParams;
@group(0) @binding(8) var<storage, read> csr_delta_chunks: array<u32>;

var<workgroup> wg_csr_any_src: u32;
var<workgroup> wg_csr_wrote: atomic<u32>;

@compute @workgroup_size(128)
fn matrix_or_csr(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let gid = wg_id.y * num_wg.x + wg_id.x;
    if (gid >= csr_params.num_items) {
        return;
    }
    let tid = local_id.x;
    let u = csr_dst_rows[gid];
    let start = csr_offsets[gid];
    let end = csr_offsets[gid + 1u];

    if (tid == 0u) {
        var found = 0u;
        for (var e = start; e < end; e = e + 1u) {
            if (csr_changed[csr_sources[e]] != 0u) {
                found = 1u;
                break;
            }
        }
        wg_csr_any_src = found;
        atomicStore(&wg_csr_wrote, 0u);
    }
    if (workgroupUniformLoad(&wg_csr_any_src) == 0u) {
        return;
    }

    let dst_off = u * csr_params.stride;
    var wrote_any = 0u;
    var chunk = 0u;
    for (var w = tid; w < csr_params.stride; w = w + WG_SIZE) {
        var acc = 0u;
        for (var e = start; e < end; e = e + 1u) {
            let v = csr_sources[e];
            let flags = csr_delta_chunks[v * csr_params.chunk_words + (chunk >> 5u)];
            if ((flags & (1u << (chunk & 31u))) != 0u) {
                acc = acc | csr_delta[v * csr_params.stride + w];
            }
        }
        chunk = chunk + 1u;
        if (acc != 0u) {
            csr_staged[dst_off + w] = csr_staged[dst_off + w] | acc;
            wrote_any = 1u;
        }
    }

    if (wrote_any != 0u) {
        atomicStore(&wg_csr_wrote, 1u);
    }
    workgroupBarrier();
    if (tid == 0u && atomicLoad(&wg_csr_wrote) != 0u) {
        csr_dirty[u] = 1u;
    }
}

// ---------------------------------------------------------------------------
// 2. Indirect read (Load) rule:
//    H(P, A) :- E(P, Q), H(Q, R), H(R, A)
//    Semi-naive modes:
//      (a) delta(Q, R)                  -> OR full(R, A)  into staged(P, A)
//      (b) full(Q, R) & changed_cols(R) -> OR delta(R, A) into staged(P, A)
//    Cooperatively caches 128-word mask chunks in workgroup SRAM.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ld_edges: array<Edge>;
@group(0) @binding(1) var<storage, read> ld_full: array<u32>;
@group(0) @binding(2) var<storage, read> ld_delta: array<u32>;
@group(0) @binding(3) var<storage, read> ld_changed: array<u32>;
@group(0) @binding(4) var<storage, read> ld_changed_cols: array<u32>;
@group(0) @binding(5) var<storage, read> ld_col_to_row: array<u32>;
@group(0) @binding(6) var<storage, read_write> ld_staged: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> ld_dirty: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> ld_params: MatrixParams;
@group(0) @binding(9) var<storage, read> ld_delta_chunks: array<u32>;
@group(0) @binding(10) var<storage, read> ld_sparse: array<u32>;
@group(0) @binding(11) var<storage, read> ld_sparse_at: array<u32>;
@group(0) @binding(12) var<storage, read> ld_sparse_len: array<u32>;

fn ld_delta_chunk(row: u32, chunk: u32) -> bool {
    let flags = ld_delta_chunks[row * ld_params.chunk_words + (chunk >> 5u)];
    return (flags & (1u << (chunk & 31u))) != 0u;
}

// Rows of more than one chunk and up to this many words accumulate a load's output in
// workgroup memory, so each source row is found once rather than once a chunk: full rows
// into `wg_ld_own`, each thread its words `tid, tid + WG_SIZE, ...`, and sparse deltas,
// scattered, into `wg_ld_acc`.
const LD_ACC_WORDS: u32 = 2048u;
var<workgroup> wg_ld_own: array<u32, 2048>;
var<workgroup> wg_ld_acc: array<atomic<u32>, 2048>;

var<workgroup> wg_ld_mask: array<u32, 128>;
var<workgroup> wg_ld_nz: array<u32, 128>;
var<workgroup> wg_ld_cnt: atomic<u32>;
var<workgroup> wg_ld_wrote: atomic<u32>;
var<workgroup> wg_ld_q_changed: u32;

@compute @workgroup_size(128)
fn matrix_or_load(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let gid = wg_id.y * num_wg.x + wg_id.x;
    if (gid >= ld_params.num_items) {
        return;
    }
    let tid = local_id.x;
    let e = ld_edges[gid];
    let stride = ld_params.stride;
    let p_off = e.u * stride;
    let q_off = e.v * stride;

    if (tid == 0u) {
        wg_ld_q_changed = ld_changed[e.v];
        atomicStore(&wg_ld_wrote, 0u);
    }
    let q_changed = workgroupUniformLoad(&wg_ld_q_changed) != 0u;

    if (stride > WG_SIZE && stride <= LD_ACC_WORDS) {
        for (var w = tid; w < stride; w = w + WG_SIZE) {
            wg_ld_own[w] = 0u;
            atomicStore(&wg_ld_acc[w], 0u);
        }
        workgroupBarrier();
        // Mode (a): delta(Q, R) -> full(R, *)
        if (q_changed) {
            for (var mask_base = 0u; mask_base < stride; mask_base = mask_base + WG_SIZE) {
                if (!ld_delta_chunk(e.v, mask_base / WG_SIZE)) {
                    continue;
                }
                if (tid == 0u) {
                    atomicStore(&wg_ld_cnt, 0u);
                }
                workgroupBarrier();
                let mw = mask_base + tid;
                var m = 0u;
                if (mw < stride) {
                    m = ld_delta[q_off + mw];
                }
                wg_ld_mask[tid] = m;
                if (m != 0u) {
                    let pos = atomicAdd(&wg_ld_cnt, 1u);
                    wg_ld_nz[pos] = tid;
                }
                workgroupBarrier();
                let nz = atomicLoad(&wg_ld_cnt);
                for (var i = 0u; i < nz; i = i + 1u) {
                    let local_rw = wg_ld_nz[i];
                    var bits = wg_ld_mask[local_rw];
                    let rw = mask_base + local_rw;
                    while (bits != 0u) {
                        let b = countTrailingZeros(bits);
                        bits = bits & (bits - 1u);
                        let col = (rw << 5u) | b;
                        if (col < ld_params.num_cols) {
                            let r = ld_col_to_row[col];
                            if (r != NO_ROW) {
                                for (var w = tid; w < stride; w = w + WG_SIZE) {
                                    wg_ld_own[w] = wg_ld_own[w] | ld_full[r * stride + w];
                                }
                            }
                        }
                    }
                }
                workgroupBarrier();
            }
        }
        // Mode (b): (full(Q, R) & changed_cols(R)) -> delta(R, *), its nonempty chunks only
        for (var mask_base = 0u; mask_base < stride; mask_base = mask_base + WG_SIZE) {
            if (tid == 0u) {
                atomicStore(&wg_ld_cnt, 0u);
            }
            workgroupBarrier();
            let mw = mask_base + tid;
            var m = 0u;
            if (mw < stride) {
                let cc = ld_changed_cols[mw];
                if (cc != 0u) {
                    m = ld_full[q_off + mw] & cc;
                }
            }
            wg_ld_mask[tid] = m;
            if (m != 0u) {
                let pos = atomicAdd(&wg_ld_cnt, 1u);
                wg_ld_nz[pos] = tid;
            }
            workgroupBarrier();
            let nz = atomicLoad(&wg_ld_cnt);
            for (var i = 0u; i < nz; i = i + 1u) {
                let local_rw = wg_ld_nz[i];
                var bits = wg_ld_mask[local_rw];
                let rw = mask_base + local_rw;
                while (bits != 0u) {
                    let b = countTrailingZeros(bits);
                    bits = bits & (bits - 1u);
                    let col = (rw << 5u) | b;
                    if (col < ld_params.num_cols) {
                        let r = ld_col_to_row[col];
                        let len = select(0u, ld_sparse_len[r], r != NO_ROW);
                        if (r != NO_ROW && len != SPARSE_DENSE) {
                            let at = ld_sparse_at[r];
                            for (var i = tid; i < len; i = i + WG_SIZE) {
                                let pair = 2u * (at + i);
                                atomicOr(&wg_ld_acc[ld_sparse[pair]], ld_sparse[pair + 1u]);
                            }
                        } else if (r != NO_ROW) {
                            for (var cw = 0u; cw < ld_params.chunk_words; cw = cw + 1u) {
                                var flags = ld_delta_chunks[r * ld_params.chunk_words + cw];
                                while (flags != 0u) {
                                    let k = countTrailingZeros(flags) + (cw << 5u);
                                    flags = flags & (flags - 1u);
                                    let w = k * WG_SIZE + tid;
                                    if (w < stride) {
                                        wg_ld_own[w] = wg_ld_own[w] | ld_delta[r * stride + w];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            workgroupBarrier();
        }
        var wrote = false;
        for (var w = tid; w < stride; w = w + WG_SIZE) {
            let acc = wg_ld_own[w] | atomicLoad(&wg_ld_acc[w]);
            if (acc != 0u) {
                atomicOr(&ld_staged[p_off + w], acc);
                wrote = true;
            }
        }
        if (wrote) {
            atomicStore(&wg_ld_wrote, 1u);
        }
        workgroupBarrier();
        if (tid == 0u && atomicLoad(&wg_ld_wrote) != 0u) {
            atomicStore(&ld_dirty[e.u], 1u);
        }
        return;
    }

    for (var out_base = 0u; out_base < stride; out_base = out_base + WG_SIZE) {
        let w = out_base + tid;
        let active_w = w < stride;
        var acc = 0u;

        // Mode (a): delta(Q, R) -> full(R, w)
        if (q_changed) {
            for (var mask_base = 0u; mask_base < stride; mask_base = mask_base + WG_SIZE) {
                if (!ld_delta_chunk(e.v, mask_base / WG_SIZE)) {
                    continue;
                }
                if (tid == 0u) {
                    atomicStore(&wg_ld_cnt, 0u);
                }
                workgroupBarrier();

                let mw = mask_base + tid;
                var m = 0u;
                if (mw < stride) {
                    m = ld_delta[q_off + mw];
                }
                wg_ld_mask[tid] = m;
                if (m != 0u) {
                    let pos = atomicAdd(&wg_ld_cnt, 1u);
                    wg_ld_nz[pos] = tid;
                }
                workgroupBarrier();

                let nz = atomicLoad(&wg_ld_cnt);
                for (var i = 0u; i < nz; i = i + 1u) {
                    let local_rw = wg_ld_nz[i];
                    var bits = wg_ld_mask[local_rw];
                    let rw = mask_base + local_rw;
                    while (bits != 0u) {
                        let b = countTrailingZeros(bits);
                        bits = bits & (bits - 1u);
                        let col = (rw << 5u) | b;
                        if (col < ld_params.num_cols) {
                            let r = ld_col_to_row[col];
                            if (r != NO_ROW && active_w) {
                                acc = acc | ld_full[r * stride + w];
                            }
                        }
                    }
                }
                workgroupBarrier();
            }
        }

        // Mode (b): (full(Q, R) & changed_cols(R)) -> delta(R, w)
        for (var mask_base = 0u; mask_base < stride; mask_base = mask_base + WG_SIZE) {
            if (tid == 0u) {
                atomicStore(&wg_ld_cnt, 0u);
            }
            workgroupBarrier();

            let mw = mask_base + tid;
            var m = 0u;
            if (mw < stride) {
                let cc = ld_changed_cols[mw];
                if (cc != 0u) {
                    m = ld_full[q_off + mw] & cc;
                }
            }
            wg_ld_mask[tid] = m;
            if (m != 0u) {
                let pos = atomicAdd(&wg_ld_cnt, 1u);
                wg_ld_nz[pos] = tid;
            }
            workgroupBarrier();

            let nz = atomicLoad(&wg_ld_cnt);
            for (var i = 0u; i < nz; i = i + 1u) {
                let local_rw = wg_ld_nz[i];
                var bits = wg_ld_mask[local_rw];
                let rw = mask_base + local_rw;
                while (bits != 0u) {
                    let b = countTrailingZeros(bits);
                    bits = bits & (bits - 1u);
                    let col = (rw << 5u) | b;
                    if (col < ld_params.num_cols) {
                        let r = ld_col_to_row[col];
                        if (r != NO_ROW && active_w
                            && ld_delta_chunk(r, out_base / WG_SIZE)) {
                            acc = acc | ld_delta[r * stride + w];
                        }
                    }
                }
            }
            workgroupBarrier();
        }

        if (acc != 0u) {
            atomicOr(&ld_staged[p_off + w], acc);
            atomicStore(&wg_ld_wrote, 1u);
        }
    }

    workgroupBarrier();
    if (tid == 0u && atomicLoad(&wg_ld_wrote) != 0u) {
        atomicStore(&ld_dirty[e.u], 1u);
    }
}

// ---------------------------------------------------------------------------
// 3. Indirect write (Store) rule:
//    H(R, A) :- E(P, Q), H(P, R), H(Q, A)
//    Semi-naive modes:
//      (a) delta(P, R) -> OR full(Q, A)  into staged(R, A)
//      (b) changed(Q)  -> for R in full(P, R), OR delta(Q, A) into staged(R, A)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> st_edges: array<Edge>;
@group(0) @binding(1) var<storage, read> st_full: array<u32>;
@group(0) @binding(2) var<storage, read> st_delta: array<u32>;
@group(0) @binding(3) var<storage, read> st_changed: array<u32>;
@group(0) @binding(4) var<storage, read> st_col_to_row: array<u32>;
@group(0) @binding(5) var<storage, read_write> st_staged: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> st_dirty: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> st_params: MatrixParams;

var<workgroup> wg_st_mask: array<u32, 128>;
var<workgroup> wg_st_nz: array<u32, 128>;
var<workgroup> wg_st_cnt: atomic<u32>;
var<workgroup> wg_st_has_q_atomic: atomic<u32>;
var<workgroup> wg_st_flag: u32;

@compute @workgroup_size(128)
fn matrix_or_store(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let gid = wg_id.y * num_wg.x + wg_id.x;
    if (gid >= st_params.num_items) {
        return;
    }
    let tid = local_id.x;
    let e = st_edges[gid];
    let stride = st_params.stride;
    let p_off = e.u * stride;
    let q_off = e.v * stride;

    // Mode (a): delta(P, R) -> OR full(Q, w) into staged(R, w)
    if (tid == 0u) {
        wg_st_flag = st_changed[e.u];
    }
    if (workgroupUniformLoad(&wg_st_flag) != 0u) {
        for (var out_base = 0u; out_base < stride; out_base = out_base + WG_SIZE) {
            let w = out_base + tid;
            let active_w = w < stride;
            let q_full = select(0u, st_full[q_off + w], active_w);

            if (tid == 0u) {
                atomicStore(&wg_st_has_q_atomic, 0u);
            }
            workgroupBarrier();
            if (q_full != 0u) {
                atomicStore(&wg_st_has_q_atomic, 1u);
            }
            workgroupBarrier();
            if (tid == 0u) {
                wg_st_flag = atomicLoad(&wg_st_has_q_atomic);
            }

            if (workgroupUniformLoad(&wg_st_flag) != 0u) {
                for (var mask_base = 0u; mask_base < stride; mask_base = mask_base + WG_SIZE) {
                    if (tid == 0u) {
                        atomicStore(&wg_st_cnt, 0u);
                    }
                    workgroupBarrier();

                    let mw = mask_base + tid;
                    let m = select(0u, st_delta[p_off + mw], mw < stride);
                    wg_st_mask[tid] = m;
                    if (m != 0u) {
                        let pos = atomicAdd(&wg_st_cnt, 1u);
                        wg_st_nz[pos] = tid;
                    }
                    workgroupBarrier();

                    let nz = atomicLoad(&wg_st_cnt);
                    for (var i = 0u; i < nz; i = i + 1u) {
                        let local_rw = wg_st_nz[i];
                        var bits = wg_st_mask[local_rw];
                        let rw = mask_base + local_rw;
                        while (bits != 0u) {
                            let b = countTrailingZeros(bits);
                            bits = bits & (bits - 1u);
                            let col = (rw << 5u) | b;
                            if (col < st_params.num_cols) {
                                let r = st_col_to_row[col];
                                if (r != NO_ROW) {
                                    if (q_full != 0u) {
                                        atomicOr(&st_staged[r * stride + w], q_full);
                                    }
                                    if (tid == 0u) {
                                        atomicStore(&st_dirty[r], 1u);
                                    }
                                }
                            }
                        }
                    }
                    workgroupBarrier();
                }
            }
        }
    }

    // Mode (b): changed(Q) -> for R in full(P, R), OR delta(Q, w) into staged(R, w)
    if (tid == 0u) {
        wg_st_flag = st_changed[e.v];
    }
    if (workgroupUniformLoad(&wg_st_flag) != 0u) {
        for (var out_base = 0u; out_base < stride; out_base = out_base + WG_SIZE) {
            let w = out_base + tid;
            let active_w = w < stride;
            let q_delta = select(0u, st_delta[q_off + w], active_w);

            if (tid == 0u) {
                atomicStore(&wg_st_has_q_atomic, 0u);
            }
            workgroupBarrier();
            if (q_delta != 0u) {
                atomicStore(&wg_st_has_q_atomic, 1u);
            }
            workgroupBarrier();
            if (tid == 0u) {
                wg_st_flag = atomicLoad(&wg_st_has_q_atomic);
            }

            if (workgroupUniformLoad(&wg_st_flag) != 0u) {
                for (var mask_base = 0u; mask_base < stride; mask_base = mask_base + WG_SIZE) {
                    if (tid == 0u) {
                        atomicStore(&wg_st_cnt, 0u);
                    }
                    workgroupBarrier();

                    let mw = mask_base + tid;
                    let m = select(0u, st_full[p_off + mw], mw < stride);
                    wg_st_mask[tid] = m;
                    if (m != 0u) {
                        let pos = atomicAdd(&wg_st_cnt, 1u);
                        wg_st_nz[pos] = tid;
                    }
                    workgroupBarrier();

                    let nz = atomicLoad(&wg_st_cnt);
                    for (var i = 0u; i < nz; i = i + 1u) {
                        let local_rw = wg_st_nz[i];
                        var bits = wg_st_mask[local_rw];
                        let rw = mask_base + local_rw;
                        while (bits != 0u) {
                            let b = countTrailingZeros(bits);
                            bits = bits & (bits - 1u);
                            let col = (rw << 5u) | b;
                            if (col < st_params.num_cols) {
                                let r = st_col_to_row[col];
                                if (r != NO_ROW) {
                                    if (q_delta != 0u) {
                                        atomicOr(&st_staged[r * stride + w], q_delta);
                                    }
                                    if (tid == 0u) {
                                        atomicStore(&st_dirty[r], 1u);
                                    }
                                }
                            }
                        }
                    }
                    workgroupBarrier();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. Bilinear (two-sided) binary matrix step (zero atomics, 8 storage buffers):
//     H(X, Y) :- E_left(X, A), H(A, B), E_right(B, Y)
//     Each workgroup owns one destination row `X` (dispatched over `0..num_rows`).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> bl_left_offsets: array<u32>;
@group(0) @binding(1) var<storage, read> bl_left_sources: array<u32>;
@group(0) @binding(2) var<storage, read> bl_right_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> bl_right_sources: array<u32>;
@group(0) @binding(4) var<storage, read> bl_delta: array<u32>;
@group(0) @binding(5) var<storage, read> bl_changed: array<u32>;
@group(0) @binding(6) var<storage, read_write> bl_staged: array<u32>;
@group(0) @binding(7) var<storage, read_write> bl_dirty: array<u32>;
@group(0) @binding(8) var<uniform> bl_params: MatrixParams;
@group(0) @binding(9) var<storage, read> bl_delta_chunks: array<u32>;

const BL_SRAM_WORDS: u32 = 1024u;

var<workgroup> wg_bl_active: atomic<u32>;
var<workgroup> wg_bl_dirty: atomic<u32>;
var<workgroup> wg_bl_tmp: array<u32, 1024>;

@compute @workgroup_size(128)
fn matrix_bilinear_csr(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.y * num_wg.x + wg_id.x;
    if (row >= bl_params.num_rows) {
        return;
    }
    let tid = local_id.x;
    let l_start = bl_left_offsets[row];
    let l_end = bl_left_offsets[row + 1u];
    if (l_start == l_end) {
        return;
    }

    if (tid == 0u) {
        atomicStore(&wg_bl_active, 0u);
        atomicStore(&wg_bl_dirty, 0u);
    }
    workgroupBarrier();

    for (var e = l_start + tid; e < l_end; e = e + WG_SIZE) {
        if (bl_changed[bl_left_sources[e]] != 0u) {
            atomicStore(&wg_bl_active, 1u);
            break;
        }
    }
    workgroupBarrier();

    if (atomicLoad(&wg_bl_active) == 0u) {
        return;
    }

    let stride = bl_params.stride;
    let num_cols = bl_params.num_cols;
    let dst_off = row * stride;
    var local_dirty = 0u;

    if (stride <= BL_SRAM_WORDS) {
        // Fast SRAM path (up to 32,768 columns): union active source delta rows once
        // into workgroup SRAM, then map columns through `right_csr`.
        for (var w = tid; w < stride; w = w + WG_SIZE) {
            var acc = 0u;
            let chunk = w / WG_SIZE;
            for (var e = l_start; e < l_end; e = e + 1u) {
                let src = bl_left_sources[e];
                let flags = bl_delta_chunks[src * bl_params.chunk_words + (chunk >> 5u)];
                if ((flags & (1u << (chunk & 31u))) != 0u) {
                    acc = acc | bl_delta[src * stride + w];
                }
            }
            wg_bl_tmp[w] = acc;
        }
        workgroupBarrier();

        for (var w = tid; w < stride; w = w + WG_SIZE) {
            let col_base = w << 5u;
            let col_end = min(col_base + 32u, num_cols);
            var out_word = 0u;
            for (var y = col_base; y < col_end; y = y + 1u) {
                let r_start = bl_right_offsets[y];
                let r_end = bl_right_offsets[y + 1u];
                for (var re = r_start; re < r_end; re = re + 1u) {
                    let b = bl_right_sources[re];
                    if ((wg_bl_tmp[b >> 5u] & (1u << (b & 31u))) != 0u) {
                        out_word = out_word | (1u << (y - col_base));
                        break;
                    }
                }
            }
            if (out_word != 0u) {
                bl_staged[dst_off + w] = bl_staged[dst_off + w] | out_word;
                local_dirty = 1u;
            }
        }
    } else {
        // General path for arbitrary `stride > 1024`: probe active source rows directly.
        for (var w = tid; w < stride; w = w + WG_SIZE) {
            let col_base = w << 5u;
            let col_end = min(col_base + 32u, num_cols);
            var out_word = 0u;
            for (var y = col_base; y < col_end; y = y + 1u) {
                let r_start = bl_right_offsets[y];
                let r_end = bl_right_offsets[y + 1u];
                var hit = false;
                for (var re = r_start; re < r_end; re = re + 1u) {
                    let b = bl_right_sources[re];
                    let bw = b >> 5u;
                    let bmask = 1u << (b & 31u);
                    for (var le = l_start; le < l_end; le = le + 1u) {
                        let src = bl_left_sources[le];
                        if (bl_changed[src] != 0u && (bl_delta[src * stride + bw] & bmask) != 0u) {
                            hit = true;
                            break;
                        }
                    }
                    if (hit) {
                        break;
                    }
                }
                if (hit) {
                    out_word = out_word | (1u << (y - col_base));
                }
            }
            if (out_word != 0u) {
                bl_staged[dst_off + w] = bl_staged[dst_off + w] | out_word;
                local_dirty = 1u;
            }
        }
    }

    if (local_dirty != 0u) {
        atomicStore(&wg_bl_dirty, 1u);
    }
    workgroupBarrier();
    if (tid == 0u && atomicLoad(&wg_bl_dirty) != 0u) {
        bl_dirty[row] = 1u;
    }
}

// ---------------------------------------------------------------------------
// 4. Commit (inline-clears `prev_changed[row]` and `dirty[row]`, writes `next_changed[row]`)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> cm_full: array<u32>;
@group(0) @binding(1) var<storage, read_write> cm_delta: array<u32>;
@group(0) @binding(2) var<storage, read_write> cm_staged: array<u32>;
@group(0) @binding(3) var<storage, read_write> cm_prev_changed: array<u32>;
@group(0) @binding(4) var<storage, read_write> cm_dirty: array<u32>;
@group(0) @binding(5) var<storage, read_write> cm_next_changed: array<u32>;
@group(0) @binding(6) var<storage, read_write> cm_round_new: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> cm_params: MatrixParams;
@group(0) @binding(8) var<storage, read_write> cm_delta_chunks: array<u32>;
@group(0) @binding(9) var<storage, read_write> cm_sparse: array<u32>;
@group(0) @binding(10) var<storage, read_write> cm_sparse_at: array<u32>;
@group(0) @binding(11) var<storage, read_write> cm_sparse_len: array<u32>;
@group(0) @binding(12) var<storage, read_write> cm_sparse_cursor: array<atomic<u32>>;

var<workgroup> wg_cm_mode: u32;
var<workgroup> wg_cm_chunks: array<atomic<u32>, 8>;
var<workgroup> wg_cm_nonzero: atomic<u32>;
var<workgroup> wg_cm_written: atomic<u32>;
var<workgroup> wg_cm_base: u32;
var<workgroup> wg_cm_sums: array<u32, 128>;

@compute @workgroup_size(128)
fn matrix_commit_dirty(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.y * num_wg.x + wg_id.x;
    if (row >= cm_params.num_rows) {
        return;
    }
    let tid = local_id.x;
    if (tid == 0u) {
        let was_dirty = cm_dirty[row] != 0u;
        let was_prev = cm_prev_changed[row] != 0u;
        if (was_dirty) {
            cm_dirty[row] = 0u;
        }
        if (was_prev) {
            cm_prev_changed[row] = 0u;
        }
        wg_cm_mode = select(select(0u, 1u, was_prev), 2u, was_dirty);
    }
    let mode = workgroupUniformLoad(&wg_cm_mode);
    if (mode == 0u) {
        return;
    }

    let off = row * cm_params.stride;
    let chunks_off = row * cm_params.chunk_words;
    if (mode == 1u) {
        if (tid == 0u) {
            cm_sparse_len[row] = 0u;
        }
        for (var k = tid; k < cm_params.chunk_words; k = k + WG_SIZE) {
            cm_delta_chunks[chunks_off + k] = 0u;
        }
        for (var w = tid; w < cm_params.stride; w = w + WG_SIZE) {
            cm_delta[off + w] = 0u;
        }
        return;
    }
    for (var k = tid; k < MAX_CHUNK_WORDS; k = k + WG_SIZE) {
        atomicStore(&wg_cm_chunks[k], 0u);
    }
    if (tid == 0u) {
        atomicStore(&wg_cm_nonzero, 0u);
        atomicStore(&wg_cm_written, 0u);
    }
    workgroupBarrier();

    var local_nonzero = 0u;
    var local_new = 0u;
    var chunk = 0u;
    for (var w = tid; w < cm_params.stride; w = w + WG_SIZE) {
        let st = cm_staged[off + w];
        cm_staged[off + w] = 0u;
        let fl = cm_full[off + w];
        let nw = st & (~fl);
        cm_delta[off + w] = nw;
        if (nw != 0u) {
            cm_full[off + w] = fl | nw;
            local_new = local_new + countOneBits(nw);
            local_nonzero = local_nonzero + 1u;
            atomicOr(&wg_cm_chunks[chunk >> 5u], 1u << (chunk & 31u));
        }
        chunk = chunk + 1u;
    }
    if (local_nonzero > 0u) {
        atomicAdd(&wg_cm_nonzero, local_nonzero);
    }
    workgroupBarrier();
    for (var k = tid; k < cm_params.chunk_words; k = k + WG_SIZE) {
        cm_delta_chunks[chunks_off + k] = atomicLoad(&wg_cm_chunks[k]);
    }

    // The row's nonzero delta words as (word, bits) pairs, when they're few and fit: a
    // kernel reading the delta then reads only them. Otherwise `SPARSE_DENSE`.
    if (tid == 0u) {
        let nonzero = atomicLoad(&wg_cm_nonzero);
        var base = SPARSE_DENSE;
        if (cm_params.sparse_capacity > 0u && nonzero <= cm_params.stride / SPARSE_FRACTION) {
            let at = atomicAdd(&cm_sparse_cursor[0], nonzero);
            if (at + nonzero <= cm_params.sparse_capacity) {
                base = at;
            }
        }
        wg_cm_base = base;
        cm_sparse_at[row] = base;
        cm_sparse_len[row] = select(SPARSE_DENSE, nonzero, base != SPARSE_DENSE);
    }
    let base = workgroupUniformLoad(&wg_cm_base);
    if (base != SPARSE_DENSE) {
        for (var w = tid; w < cm_params.stride; w = w + WG_SIZE) {
            let nw = cm_delta[off + w];
            if (nw != 0u) {
                let at = base + atomicAdd(&wg_cm_written, 1u);
                cm_sparse[2u * at] = w;
                cm_sparse[2u * at + 1u] = nw;
            }
        }
    }

    wg_cm_sums[tid] = local_new;
    workgroupBarrier();

    var step = WG_SIZE >> 1u;
    while (step > 0u) {
        if (tid < step) {
            wg_cm_sums[tid] = wg_cm_sums[tid] + wg_cm_sums[tid + step];
        }
        workgroupBarrier();
        step = step >> 1u;
    }

    if (tid == 0u && wg_cm_sums[0] > 0u) {
        cm_next_changed[row] = 1u;
        atomicAdd(&cm_round_new[0], wg_cm_sums[0]);
    }
}

@group(0) @binding(0) var<storage, read> rc_changed: array<u32>;
@group(0) @binding(1) var<storage, read> rc_col_to_row: array<u32>;
@group(0) @binding(2) var<storage, read_write> rc_changed_cols: array<u32>;
@group(0) @binding(3) var<uniform> rc_params: MatrixParams;

@compute @workgroup_size(128)
fn refresh_changed_cols(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let w = (wg_id.y * num_wg.x + wg_id.x) * WG_SIZE + local_id.x;
    if (w >= rc_params.stride) {
        return;
    }
    var mask = 0u;
    let base = w << 5u;
    let limit = min(32u, rc_params.num_cols - base);
    for (var b = 0u; b < limit; b = b + 1u) {
        let row = rc_col_to_row[base + b];
        if (row != NO_ROW && rc_changed[row] != 0u) {
            mask = mask | (1u << b);
        }
    }
    rc_changed_cols[w] = mask;
}

// ---------------------------------------------------------------------------
// 5. Unary Bitset Frontier expansion:
//    H(Y) :- H(X), E(X, Y)
// ---------------------------------------------------------------------------
struct ReachParams {
    frontier_len: u32,
}

@group(0) @binding(0) var<storage, read> r_offsets: array<u32>;
@group(0) @binding(1) var<storage, read> r_neighbors: array<u32>;
@group(0) @binding(2) var<storage, read> r_frontier_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> r_visited: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> r_frontier_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> r_out_count: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> r_in_count: array<u32>;

var<workgroup> wg_r_count: atomic<u32>;
var<workgroup> wg_r_base: u32;

// Newly discovered nodes are kept per thread and reserved in the output frontier with one
// global atomicAdd per workgroup instead of one per node; a thread that discovers more than
// `R_LOCAL` nodes appends the rest directly.
const R_LOCAL: u32 = 16u;

@compute @workgroup_size(128)
fn reach_step(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let tid = (wg_id.y * num_wg.x + wg_id.x) * WG_SIZE + local_id.x;
    if (local_id.x == 0u) {
        atomicStore(&wg_r_count, 0u);
    }
    workgroupBarrier();

    var found: array<u32, 16>;
    var n = 0u;
    if (tid < r_in_count[0]) {
        let u = r_frontier_in[tid];
        let start = r_offsets[u];
        let end = r_offsets[u + 1u];
        for (var e = start; e < end; e = e + 1u) {
            let v = r_neighbors[e];
            let mask = 1u << (v & 31u);
            let old = atomicOr(&r_visited[v >> 5u], mask);
            if ((old & mask) == 0u) {
                if (n < R_LOCAL) {
                    found[n] = v;
                    n = n + 1u;
                } else {
                    let pos = atomicAdd(&r_out_count[0], 1u);
                    r_frontier_out[pos] = v;
                }
            }
        }
    }
    var offset = 0u;
    if (n > 0u) {
        offset = atomicAdd(&wg_r_count, n);
    }
    workgroupBarrier();
    if (local_id.x == 0u) {
        let total = atomicLoad(&wg_r_count);
        var base = 0u;
        if (total > 0u) {
            base = atomicAdd(&r_out_count[0], total);
        }
        wg_r_base = base;
    }
    let base = workgroupUniformLoad(&wg_r_base);
    for (var i = 0u; i < n; i = i + 1u) {
        r_frontier_out[base + offset + i] = found[i];
    }
}

// Between two `reach_step` rounds, on one thread: turns the frontier the last round found
// into the next round's indirect dispatch size, and zeroes the counter the next round
// appends to. The rounds then run back to back on the GPU, without the CPU reading the
// frontier's size after each.
@group(0) @binding(0) var<storage, read> rp_found: array<u32>;
@group(0) @binding(1) var<storage, read_write> rp_args: array<u32>;
@group(0) @binding(2) var<storage, read_write> rp_next_out: array<u32>;

@compute @workgroup_size(1)
fn reach_prepare() {
    let groups = (rp_found[0] + WG_SIZE - 1u) / WG_SIZE;
    let x = min(groups, 65535u);
    rp_args[0] = x;
    rp_args[1] = select(1u, (groups + x - 1u) / max(x, 1u), x > 0u);
    rp_args[2] = 1u;
    rp_next_out[0] = 0u;
}

// ---------------------------------------------------------------------------
// 7. Distinct-count per key over dense CSR:
//    H(X, count(Y)) :- E(X, Y)
//    Counts distinct `u32` neighbors per key `u in 0..num_nodes` without
//    atomics for degree <= 64; rare hubs with degree > 64 write sentinel
//    `NO_ROW` (0xFFFFFFFF) and flag `cd_overflow` for exact CPU fixup.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> cd_offsets: array<u32>;
@group(0) @binding(1) var<storage, read> cd_neighbors: array<u32>;
@group(0) @binding(2) var<storage, read_write> cd_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> cd_overflow: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> cd_params: ReachParams;

@compute @workgroup_size(128)
fn count_distinct_csr(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let u = (wg_id.y * num_wg.x + wg_id.x) * WG_SIZE + local_id.x;
    if (u >= cd_params.frontier_len) {
        return;
    }
    let start = cd_offsets[u];
    let end = cd_offsets[u + 1u];
    let deg = end - start;
    if (deg <= 1u) {
        cd_counts[u] = deg;
        return;
    }
    if (deg > 64u) {
        cd_counts[u] = NO_ROW;
        atomicStore(&cd_overflow[0], 1u);
        return;
    }
    var distinct = 1u;
    for (var i = 1u; i < deg; i = i + 1u) {
        let v = cd_neighbors[start + i];
        var dup = false;
        for (var j = 0u; j < i; j = j + 1u) {
            if (cd_neighbors[start + j] == v) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            distinct = distinct + 1u;
        }
    }
    cd_counts[u] = distinct;
}
