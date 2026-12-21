//! The intent decoder as arithmetic: bytes in, logits out.
//!
//! This is a port of the decode path in `model/v2.py` (block, pool, slow path),
//! `model/v5.py` (gated grafts) and `model/kvcache.py` (`SlowStepper`): one
//! block pass per byte over the checkpoint's carried window, four sink slots
//! per head, a tile-keyed bank on the blocks that declare `exact`, a 4-level
//! delta rule closed once per tile, and `zp` mixing of the eight layers' tile
//! means. Geometry comes from the checkpoint: tensor shapes give the widths,
//! and the dump's `__geometry.*` entries give the carried window, the tile
//! clock and the band the mask anchors to. A model with different widths, or
//! an arm trained at 32/32, therefore loads as itself rather than being run
//! with the shipped arm's constants.
//!
//! Arithmetic is f32: eight lanes with fused multiply-add where the processor
//! has them, four accumulators in f64 where it does not, chosen at run time by
//! asking the processor. Neither is bit-identical to BLAS, which is why the port
//! ships with a parity gate rather than a claim: what must match is the proposed
//! bytes, and the gate compares those.

use crate::codec;
use crate::copy::{CopyGate, CopyState};
use crate::engram::{Engram, ResidualEngram};
use crate::weight::Weights;
use std::sync::Arc;

pub const VOCAB: usize = 260;
// The optional-feature modules repeat the vocabulary width so they can stand
// alone; this is the one place that guarantees they cannot drift apart.
const _: () = assert!(crate::copy::VOCAB == VOCAB);
const _: () = assert!(crate::engram::VOCAB == VOCAB);
const RMS_EPS: f32 = 1e-6;
/// The default key width in bytes: `pack_keys` folds eight bytes in base 261.
/// `__geometry.key_order` may ask for the 16-byte mixed key instead.
const DEFAULT_KEY_ORDER: usize = 8;

/// What the persistent index stores per key (`model/v6.py` `index_val`).
///
/// The numeric sidecar encoding is fixed: 0 tile, 1 byte, 2 logit, 3 next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndexVal {
    /// The tile summary `z`, read back as a residual.
    Tile,
    /// The id of the byte that followed the key, read back as a logit bonus.
    Byte,
    /// A one-hot distribution over the next byte, added to the logits.
    Logit,
    /// The embedding of the byte that followed the key, read back as a
    /// residual like [`IndexVal::Tile`].
    Next,
}

/// The geometry the shipped arm was trained with, and the fallback for a dump
/// written before the dump recorded geometry.
const DEFAULT_WINDOW: usize = 128;
const DEFAULT_TILE: usize = 64;
const DEFAULT_BAND: usize = 64;

/// Optional-feature bits: the low bits of `features()` are build
/// capabilities, these are features the caller can switch with
/// `rb_set_features`.
pub const FEATURE_POINTER: u32 = 256;
pub const FEATURE_THINK: u32 = 512;
pub const FEATURE_COPY_GATE: u32 = 1024;
pub const FEATURE_INDEX: u32 = 2048;
pub const FEATURE_ENGRAM: u32 = 4096;
pub const FEATURE_SUMMARIES: u32 = 8192;
pub const FEATURE_CONV_STEM: u32 = 16384;

/// One `__geometry.<name>` entry, or the shipped default when the dump has
/// none. A recorded zero is refused: a zero tile or band would divide by zero
/// in the tile clock rather than fail at the edge.
#[derive(Clone, Copy)]
pub struct Cfg {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub hd: usize,
    pub sinks: usize,
    pub tile: usize,
    pub window: usize,
    pub band: usize,
    /// Index/copy key width in bytes: 8 (default) or 16.
    pub key_order: usize,
    /// What the persistent index stores.
    pub index_val: IndexVal,
    /// Weight of the index's logit contribution in byte/logit modes.
    pub index_w: f32,
    /// 1 direct-mapped, 2 two-way associative.
    pub index_ways: usize,
    /// How many keys survive a tile join (`model/carry.py` `wlim`).
    pub win_kv: usize,
    /// Summary slots carried between the sink and the recent keys.
    pub summary_tiles: usize,
    /// Kernel/stride of the summary compressor.
    pub summary_rate: usize,
    /// Oldest keys kept verbatim before the summaries.
    pub sink_tiles: usize,
    pub keep: usize,
    pub cap: usize,
    pub ffn: usize,
    pub experts: usize,
    pub top_k: usize,
    pub levels: usize,
    pub branch: usize,
}

/// A learned carry compressor (`model/carry.py` `SummaryConv`): the per-head
/// Conv1d whose kernel and stride are both the summary rate.
struct SummaryConv {
    /// (hd, hd, rate) in PyTorch's [out][in][kernel] order.
    weight: Vec<f32>,
    /// (hd,)
    bias: Vec<f32>,
}

/// One depthwise causal convolution branch of the byte stem. The weight is
/// PyTorch's Conv1d layout `(d, 1, kernel)` flattened: `w[c * kernel + j]`
/// multiplies channel `c` at lag `(kernel - 1 - j) * dilation`.
struct ConvBranch {
    kernel: usize,
    dilation: usize,
    weight: Vec<f32>,
}

/// A graftable ConvByte-Stem: depthwise causal convolutions over the byte
/// embeddings, summed, activated with SiLU and added back through a learned
/// per-channel scale. Zero-initialised weights make the graft an exact
/// identity while leaving the gradient path open.
///
/// The streaming history is `history` input vectors (`history` bytes of
/// context) carried in [`State::conv_buf`]; a call that starts mid-stream
/// therefore sees exactly the context a single pass over the whole sequence
/// would have seen.
struct ConvStem {
    branches: Vec<ConvBranch>,
    scale: Vec<f32>,
    /// Longest look-back over all branches, in byte positions.
    history: usize,
}
/// Slots per copy-on-write page of a persistent index. A store touches one
/// page per written slot; a snapshot shares every untouched page with the
/// live state instead of copying the whole table.
const INDEX_PAGE_SLOTS: usize = 256;

/// One page of a persistent index: up to `INDEX_PAGE_SLOTS` slots of the
/// table plus their bookkeeping, kept together so a store to any field of a
/// slot copies exactly one page.
#[derive(Clone)]
struct IndexPage {
    table: Vec<f32>, // (slots, vw)
    seen: Vec<f32>,  // (slots,)
    fp: Vec<i64>,    // (slots,)
    age: Vec<i64>,   // (slots,)
    pos: Vec<i64>,   // (slots,)
}

/// One persistent index's mutable state: what a reset puts back and what a
/// snapshot carries. `seen` is float in the reference; the integer fields
/// arrive as a rounded f32 copy plus exact 16-bit limbs, and are reconstructed
/// from the limbs on load so a real 8-gram key still matches.
///
/// The table is paged behind `Arc`s: `Clone` copies the page pointers and the
/// metadata only, so a snapshot (or a reset back to the loaded state) is
/// O(pages) regardless of the table size. A store copies at most the one page
/// it writes, and retrieval never clones.
#[derive(Clone)]
struct IndexState {
    pages: Vec<Arc<IndexPage>>,
    size: usize,
    vw: usize,
    tick: i64,
}
/// The persistent cross-stream index (`model/v6.py` `PersistentIndex`) plus
/// the projections and gate that turn a retrieved row into a residual.
struct PersistentIndex {
    size: usize,
    /// 1 direct-mapped, 2 two-way associative (`model/v6.py` `ways`).
    ways: usize,
    /// Value width in floats: `index_state.table`'s second dimension.
    vw: usize,
    /// What a retrieved row is: a residual, a byte id or a logit vector.
    val: IndexVal,
    /// Weight of a byte/logit contribution to the output logits.
    w: f32,
    /// Key width in bytes (8 or 16).
    order: usize,
    /// (d, d), no bias. Empty for byte/logit modes when the dump omits it:
    /// the reference never calls these projections there.
    proj: Vec<f32>,
    /// (d,) and a scalar: `idx_gate` is a Linear with a bias.
    gate_w: Vec<f32>,
    gate_b: f32,
    /// `gates.index`, 1.0 when the graft has no gate.
    g: f32,
    st: IndexState,
    /// The state at load; `reset` puts it back.
    base: IndexState,
    /// The last (up to) order-1 bytes of the stream, so the n-gram key at the
    /// next position is these plus that position's byte.
    hist: Vec<u16>,
    /// The keys of the open tile in position order. A call appends, the tile
    /// close stores them and clears the buffer.
    tile_keys: Vec<i64>,
    /// Position modes store every position but the last of a call. The last
    /// one's next byte is only known by the following call, so its key and
    /// position wait here and are stored before that call's retrieval.
    pending: Option<(i64, i64)>,
}
/// Inference-time thinking mode, matching `model/v6.py`'s `think_mode`.
///
/// `Naive` re-applies the whole block stack (`steps` passes), `Damped` takes
/// `steps` damped Euler sub-steps of the whole stack, and `DampedLayer` does
/// the same per layer inside the inclusive `[lo, hi]` window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThinkMode {
    Off,
    Naive,
    Damped,
    DampedLayer,
}

/// A validated think configuration. `lo`/`hi` are already resolved against
/// the model's layer count: a caller's negative index means the Python v6
/// default (`lo = nblk // 4`, `hi = lo + max(1, nblk // 2) - 1`).
#[derive(Clone, Copy, Debug)]
pub struct ThinkCfg {
    pub mode: ThinkMode,
    pub steps: u32,
    pub anchor: f32,
    pub lo: usize,
    pub hi: usize,
}

/// Optional learned pointer head (`model/v6.py` `_head_biases`, pointer
/// branch). Weights stay f32 even under `REBAR_RS_F16`: they are O(d^2) and
/// the pointer path is already the optional, allocation-tolerant one.
struct Pointer {
    q: Vec<f32>,      // (d, d)
    k: Vec<f32>,      // (d, d)
    gate_w: Vec<f32>, // (1, d)
    gate_b: f32,
    temp: f32,
}

pub struct Block {
    n1: Vec<f32>,
    qkv: Vec<f32>,
    qkv_h: Option<Vec<u16>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    rope_inv: Vec<f32>,
    sink_k: Vec<f32>,
    sink_v: Vec<f32>,
    out: Vec<f32>,
    out_h: Option<Vec<u16>>,
    n2: Vec<f32>,
    w1: Vec<f32>,
    w1_h: Option<Vec<u16>>,
    w2: Vec<f32>,
    w2_h: Option<Vec<u16>>,
    w3: Vec<f32>,
    w3_h: Option<Vec<u16>>,
    sq: Option<Vec<f32>>,
    sq_h: Option<Vec<u16>>,
    sg_w: Option<Vec<f32>>,
    sg_b: f32,
}

struct Pool {
    routers: Vec<Vec<f32>>,
    // transposes built at load for the grouped GEMM path:
    // w1t[e] is (2*half, d), w2t[e] is (d, half), row-major for matmat_rows.
    w1t: Vec<f32>,
    w1t_h: Option<Vec<u16>>,
    w2t: Vec<f32>,
    w2t_h: Option<Vec<u16>>,
    experts: usize,
    top_k: usize,
    half: usize,
}

struct Slow {
    gates: Vec<f32>,
    wq: Vec<f32>,
    wq_h: Option<Vec<u16>>,
    wk: Vec<f32>,
    wk_h: Option<Vec<u16>>,
    wv: Vec<f32>,
    wv_h: Option<Vec<u16>>,
    read_proj: Vec<f32>,
    read_proj_h: Option<Vec<u16>>,
    erase_w: Vec<f32>,
    erase_b: Vec<f32>,
    write_w: Vec<f32>,
    write_b: Vec<f32>,
    branch: usize,
    levels: usize,
}

#[derive(Clone)]
pub struct State {
    t: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    n: usize,
    k0: usize,
    ring0: usize,
    bank: Vec<f32>,
    mems: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    tile_sums: Vec<Vec<f32>>,
    tile_n: usize,
    /// Pointer history: one key per past position (`ptr_ids.len() * d`
    /// floats, row-major) and the byte id at each past position. The Python
    /// stepper keeps the same list as `(k_cur, ids)` per call; flattening it
    /// is the same sequence and makes a snapshot one clone.
    ptr_keys: Vec<f32>,
    ptr_ids: Vec<u16>,
    /// ConvByte-Stem history: `history * d` floats, oldest first.
    conv_buf: Vec<f32>,
}
/// One unit of tile-parallel work. A closed enum instead of a boxed
/// closure, so no job is boxed: the prefill loops hand these to the pool,
/// tensors named by address because the caller keeps them alive until the
/// pool drains. `Copy` so a worker can take its job out of the shared list
/// without a lock.
#[derive(Clone, Copy)]
pub enum Job {
    Matmat {
        xt: usize,
        nt: usize,
        w: usize,
        out_n: usize,
        in_n: usize,
        out: usize,
        lo: usize,
        hi: usize,
    },
    /// The same row range of a matrix product, with the weights stored as
    /// halves: `wh` is the f16 copy the job reads.
    MatmatF16 {
        xt: usize,
        nt: usize,
        wh: usize,
        out_n: usize,
        in_n: usize,
        out: usize,
        lo: usize,
        hi: usize,
    },
    Gemm {
        x: usize,
        nt: usize,
        w: usize,
        out_n: usize,
        in_n: usize,
        out: usize,
        lo: usize,
        cn: usize,
    },
    /// A row range of one matrix-vector product: the decode-step unit.
    Matvec {
        x: usize,
        w: usize,
        /// f16 copy of `w`, or 0 when only f32 exists.
        wh: usize,
        out_n: usize,
        in_n: usize,
        out: usize,
        lo: usize,
        hi: usize,
    },
    Attend {
        q: usize,
        kk: usize,
        vv: usize,
        sk: usize,
        sv: usize,
        bk: usize,
        bv: usize,
        out: usize,
        acc: usize,
        n: usize,
        h: usize,
        hd: usize,
        sinks: usize,
        cap: usize,
        cut: usize,
        nbank: usize,
        ring0: usize,
        scale: f32,
        j0: usize,
        nw: usize,
        items: usize,
        use_exp: bool,
    },
    /// One index of a scoped elementwise pass: `call(data, idx)` runs the
    /// caller's closure on row `idx`. `data` is the closure's address, kept
    /// alive by the caller until the pool drains.
    Call {
        data: usize,
        call: fn(usize, usize),
        idx: usize,
    },
}
/// Versioned container for [`SpecSnapshot::encode`]. A decode refuses any
/// other magic or version rather than reinterpreting an older layout.
pub const SNAPSHOT_MAGIC: &[u8; 4] = b"RBSS";
pub const SNAPSHOT_VERSION: u32 = 2;

#[derive(Clone)]
pub struct SpecSnapshot {
    t: usize,
    n: usize,
    /// The ring was saved whole, so the KV list covers every slot and can be
    /// written in physical order (the layout that lets branches share pages).
    ring_full: bool,
    cap: usize,
    hd: usize,
    k0: usize,
    ring0: usize,
    tile_n: usize,
    tile_sums: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    bank: Vec<f32>,
    mems: Option<Vec<Vec<f32>>>,
    kv: Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)>,
    ptr_keys: Vec<f32>,
    ptr_ids: Vec<u16>,
    /// ConvByte-Stem history at the snapshotted position.
    conv_buf: Vec<f32>,
    copy: CopyState,
    eng_hist: Vec<u16>,
    /// The persistent index's mutable state, when the chunk may write it (or
    /// when this is a full snapshot).
    index: Option<IndexState>,
    idx_hist: Vec<u16>,
    idx_tile_keys: Vec<i64>,
    /// A position-mode store waiting for the next byte.
    idx_pending: Option<(i64, i64)>,
}
/// Reusable buffers for one step. Every vector is cleared and resized in
/// place, so a steady-state decode allocates nothing here: the capacity
/// earned by the first step (or by the largest prefill chunk) is kept for
/// the life of the decoder. Taken out of `Decoder` for the duration of a
/// step so the step can hold it mutably while it still borrows `self`.
#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    kk: Vec<f32>,
    vv: Vec<f32>,
    att: Vec<f32>,
    sin_t: Vec<f32>,
    cos_t: Vec<f32>,
    acc: Vec<f32>,
    oall: Vec<f32>,
    qs_all: Vec<f32>,
    bank_sc: Vec<f32>,
    xm_all: Vec<f32>,
    h1_all: Vec<f32>,
    h3_all: Vec<f32>,
    o_all: Vec<f32>,
    sc_all: Vec<f32>,
    probs: Vec<f32>,
    order: Vec<usize>,
    offs: Vec<usize>,
    groups: Vec<Vec<(usize, f32)>>,
    xg: Vec<f32>,
    h_all: Vec<f32>,
    a_all: Vec<f32>,
    o_grp: Vec<f32>,
    out_i: Vec<f32>,
    wof: Vec<f32>,
    xn_all: Vec<f32>,
    xl: Vec<f32>,
    attn_acc: Vec<f32>,
    // close_tile
    ct_means: Vec<Vec<f32>>,
    ct_zp: Vec<f32>,
    ct_z: Vec<f32>,
    ct_mix: Vec<f32>,
    ct_q: Vec<f32>,
    ct_k: Vec<f32>,
    ct_v: Vec<f32>,
    ct_mk: Vec<f32>,
    ct_erase: Vec<f32>,
    ct_write: Vec<f32>,
    ct_upd: Vec<f32>,
    ct_read: Vec<f32>,
    ct_rv: Vec<f32>,
    // compress_carry: one head's carried keys/values and the rewritten carry
    // for that head. Taken out of the scratch while all four are live, because
    // the rewrite reads the source and writes the result at the same time.
    ct_src_k: Vec<f32>,
    ct_src_v: Vec<f32>,
    ct_res_k: Vec<f32>,
    ct_res_v: Vec<f32>,
    // index retrieval: the projected table row.
    ix_proj: Vec<f32>,
    // index retrieval in byte/logit modes: one entry per call position.
    // ix_byte is the stored id (-1 = no contribution), ix_w the weight, and
    // ix_logit holds n * VOCAB values for logit mode.
    ix_byte: Vec<i64>,
    ix_w: Vec<f32>,
    ix_logit: Vec<f32>,
    /// A copy of the step's input for the conv stem: the conv reads the
    /// unmodified residual stream while the stem's output is accumulated
    /// into `x` in place.
    conv_in: Vec<f32>,
}

/// Resize in place and hand out the first `len` elements. Values are not
/// zeroed: every caller below writes what it reads, and an accumulator that
/// needs a zero start clears itself.
fn sized(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    buf.resize(len, 0.0);
    &mut buf[..len]
}

/// The identity permutation, so a stable sort breaks ties by token id the way
/// Python's `sorted(range(n), key=..., reverse=True)` does.
fn identity_order(buf: &mut Vec<usize>, len: usize) -> &mut [usize] {
    buf.resize(len, 0);
    for (i, v) in buf[..len].iter_mut().enumerate() {
        *v = i;
    }
    &mut buf[..len]
}

/// Per-section timings for one step, accumulated across think passes.
#[derive(Default)]
struct Segs {
    pre: std::time::Duration,
    attn: std::time::Duration,
    out: std::time::Duration,
    bank: std::time::Duration,
    ffn: std::time::Duration,
    pool: std::time::Duration,
}
pub struct Decoder {
    pub cfg: Cfg,
    emb: Vec<f32>,
    emb_h: Option<Vec<u16>>,
    norm: Vec<f32>,
    blocks: Vec<Block>,
    pool: Option<Pool>,
    slow: Option<Slow>,
    zp_w: Vec<f32>,
    g_bank: f32,
    g_moe: f32,
    g_slow: f32,
    g_zp: f32,
    /// Bit mask of components to skip, for bisecting a parity difference:
    /// 1 pool, 2 mlp, 4 bank, 8 slow. Zero in every real run.
    skip: u32,
    pub debug: bool,
    /// Test-only: attention inside one call is bidirectional (every row sees
    /// every row of the call) instead of causal. Off in every real run;
    /// `rb_set_bidir` flips it for the refinement probe.
    pub bi_block: bool,
    rope_shared: bool,
    pub trace: Vec<(String, Vec<f32>)>,
    pub st: State,
    exec: Option<WorkerPool>,
    /// Environment read once at load instead of once per step. Tests that
    /// exercise a switch must set the variable before opening the decoder.
    profile: bool,
    gemm: bool,
    pool_group: bool,
    /// Batch independent GEMMs of the MoE experts into one dispatch.
    moe_batch: bool,
    /// Batch the MLP's independent w1/w3 pair into one dispatch.
    mlp_batch: bool,
    noexp: bool,
    think: ThinkCfg,
    /// Active optional-feature mask (bits >= 256). `features()` reports what
    /// the handle *can* do; this reports what the caller turned on.
    active_features: u32,
    ptr: Option<Pointer>,
    /// Narration telemetry from the last traced call: three f32 per
    /// position the pointer block processed (copy weight, source position,
    /// source mass). Filled only while `trace_pick` is set, so the ordinary
    /// path pays one branch per position rather than a record per byte.
    pub pick_trace: Vec<f32>,
    trace_pick: bool,
    /// Copy gate weights, when the dump carries them (`model/v7.py`).
    copy_gate: Option<CopyGate>,
    /// The streaming index and byte history the copy gate reads. Session
    /// state: reset clears it, a snapshot carries it.
    copy_state: CopyState,
    /// Hashed n-gram prior weights, when the dump carries them.
    engram: Option<Engram>,
    /// Residual engram weights (`model/engram.py`), when the dump carries
    /// them: the same feature bit as the additive prior above, but added to
    /// the input embeddings instead of the logits. A dump may carry one
    /// variant, never both.
    res_engram: Option<ResidualEngram>,
    /// The last few bytes the engram read: the longest order is 4, so four
    /// ids always contain every history a position can reach. The residual
    /// variant keeps only the current tile's bytes here and empties it at a
    /// tile boundary; the two variants never load together.
    eng_hist: Vec<u16>,
    /// The learned carry compressor, when the dump carries one.
    summary: Option<SummaryConv>,
    /// The optional ConvByte-Stem at the byte boundary.
    conv_stem: Option<ConvStem>,
    /// The persistent index, when the dump carries both its projections and
    /// its table.
    index: Option<PersistentIndex>,
    /// Whether f16 mode kept the f32 masters it converted (opt-in).
    masters_kept: bool,
    /// Serve a row batch's attention sweep through the worker pool instead of
    /// one row at a time (`RB_ATTN_ROWS`). Off by default: it only pays when
    /// there is a pool, and the serial sweep is the reference it is checked
    /// against.
    pub attn_rows: bool,
    /// Print the per-step attention share to stderr (`RB_PROFILE_ROWS`).
    pub rows_profile: bool,
    scratch: Scratch,
}

// Submodules extracted from this file. Public items keep their original
// `rebar_decoder::model::...` paths through these re-exports.
mod geometry;
mod index_state;
mod runtime;
mod snapshot;
mod think;

pub use runtime::WorkerPool;
pub(super) use runtime::par_rows;

mod kernels_activation;
mod kernels_attention;
mod kernels_f16;
mod kernels_matmul;
mod kernels_matvec;
mod kernels_sampling;
mod kernels_simd;
mod kernels_summary;

mod block;
mod grafts;
mod handle;
mod index_ops;
mod load;
pub mod serving;
pub mod serving_sched;
mod snapshot_ops;
mod step;
mod conv;

pub(super) use geometry::*;
pub(super) use kernels_activation::*;
pub(super) use kernels_attention::*;
pub(super) use kernels_f16::*;
pub(super) use kernels_matmul::*;
pub(super) use kernels_matvec::*;
pub(super) use kernels_sampling::*;
pub(super) use kernels_simd::*;
pub(super) use kernels_summary::*;
pub use think::{default_active_features, resolve_think};

#[cfg(test)]
mod f16_kernel_tests;
#[cfg(test)]
mod tests;
