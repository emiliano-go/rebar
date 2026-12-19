//! General gated per-session injection: context-conditioned deltas applied to
//! the decoder's own block computations without touching the loaded weights.
//!
//! The organ-side experiment (`training/fusion/weight_inject.py`) compares
//! pathways: prompt bytes, hidden-state fusion, and writing the model's
//! weights or biases for one request. This module is the serving half of the
//! third family. A payload is a small set of per-layer, per-module deltas -
//! an additive bias, a FiLM row scale+shift, a low-rank factor pair, or a
//! steering vector - each with its own gate. The base weights are read-only:
//! a delta is arithmetic on the module's *output* (and, for low rank, its
//! input), never an edit of a `Block` tensor, so two handles cannot share a
//! mutated weight and a dropped injection restores the baseline exactly.
//!
//! Identity is exact. A zero gate, an empty set, or a module whose payload is
//! all zeros makes [`Injection::apply`] return before touching a float, and
//! [`Injection::digest`] returns 0, so the baseline path is bit for bit what
//! it was and a prefix/snapshot tag that mixes the digest in is unchanged.
//!
//! Per-session means per-handle: one `Decoder` owns one `Injection`, the
//! deltas are applied row by row to the call's positions with no state carried
//! between rows, and a handle that never sets one is the baseline. Batching
//! several *sessions* in one handle is not expressible (the KV ring is shared);
//! batching several *rows* of one session is, and a row's delta never reads
//! another row.
//!
//! Every mutation goes through a bounded journal, so a caller can roll a
//! session back to an earlier configuration (`rb_inject_rollback`). The
//! payload bound is [`MAX_PAYLOAD`] floats per handle and the journal keeps at
//! most [`MAX_JOURNAL_BYTES`] of previous states.

/// Which block module a delta targets. The shapes are the decoder's own:
/// `qkv` is (3d, d), `out` (d, d), `w1` (ffn, d), `w2` (d, ffn).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InjectTarget {
    Qkv = 0,
    Out = 1,
    W1 = 2,
    W2 = 3,
}

impl InjectTarget {
    pub const ALL: [InjectTarget; 4] = [
        InjectTarget::Qkv,
        InjectTarget::Out,
        InjectTarget::W1,
        InjectTarget::W2,
    ];

    pub fn from_u32(v: u32) -> Option<InjectTarget> {
        match v {
            0 => Some(InjectTarget::Qkv),
            1 => Some(InjectTarget::Out),
            2 => Some(InjectTarget::W1),
            3 => Some(InjectTarget::W2),
            _ => None,
        }
    }

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            InjectTarget::Qkv => "qkv",
            InjectTarget::Out => "out",
            InjectTarget::W1 => "w1",
            InjectTarget::W2 => "w2",
        }
    }

    fn slot(self) -> usize {
        self as usize
    }
}

/// What a payload writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InjectKind {
    /// `y += gate * b`.
    Bias = 1,
    /// `y = y * (1 + gate * g) + gate * s`.
    Film = 2,
    /// `y += gate * B (A x)`, `A` is (rank, in), `B` is (out, rank).
    LowRank = 3,
    /// `y += gate * v`, a named steering vector (same arithmetic as a bias,
    /// kept distinct so an exported payload says what it was trained as).
    Steer = 4,
}

impl InjectKind {
    pub fn from_u32(v: u32) -> Option<InjectKind> {
        match v {
            1 => Some(InjectKind::Bias),
            2 => Some(InjectKind::Film),
            3 => Some(InjectKind::LowRank),
            4 => Some(InjectKind::Steer),
            _ => None,
        }
    }

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            InjectKind::Bias => "bias",
            InjectKind::Film => "film",
            InjectKind::LowRank => "lowrank",
            InjectKind::Steer => "steer",
        }
    }
}

/// The largest payload one handle accepts, in f32 elements (64 MiB). The
/// full weight-injection arm is 1.5M parameters for the shipped geometry, so
/// this leaves room for several live variants without letting a bad length
/// field reserve the machine.
pub const MAX_PAYLOAD: usize = 64 << 20;

/// The largest rank a low-rank delta may use.
pub const MAX_RANK: usize = 64;

/// How many previous states the journal keeps, and how many bytes of payload
/// they may hold together. A state larger than the byte cap is not journalled
/// (the mutation still applies); `rollback` then reports how far it got.
pub const MAX_JOURNAL_ENTRIES: usize = 8;
pub const MAX_JOURNAL_BYTES: usize = 32 << 20;

/// A refused mutation. The ABI maps these to its return codes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InjectError {
    /// Null data, a non-finite gate or payload, or a shape that does not
    /// describe the target module.
    BadArgs,
    /// Unknown target/kind, or a layer outside the handle's stack.
    Unsupported,
    /// The payload would push the handle over [`MAX_PAYLOAD`].
    TooLarge,
}

impl InjectError {
    pub fn code(self) -> i32 {
        match self {
            InjectError::BadArgs => 1,
            InjectError::Unsupported => 2,
            InjectError::TooLarge => 3,
        }
    }
}

/// One module's delta: the payload plus the shape it was validated against.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleInjection {
    kind: InjectKind,
    gate: f32,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    /// `bias` (Bias/Steer), `scale` and `shift` (Film), or `a`/`b` (LowRank).
    bias: Vec<f32>,
    scale: Vec<f32>,
    shift: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl ModuleInjection {
    /// Validate one payload against the target module's shape.
    ///
    /// `data` is the flat payload and `(rows, rank, cols)` its declared shape,
    /// which must agree with the target:
    /// - Bias/Steer: rows 1, rank 1, cols `out`, `out` values;
    /// - Film: rows 2, rank 1, cols `out`, `2 * out` values (scale then shift);
    /// - LowRank: rows `out`, rank `r <= MAX_RANK`, cols `in`,
    ///   `r * in + out * r` values (A then B).
    pub fn new(
        kind: InjectKind,
        gate: f32,
        data: &[f32],
        rows: usize,
        rank: usize,
        cols: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<ModuleInjection, InjectError> {
        if !gate.is_finite() || data.iter().any(|v| !v.is_finite()) {
            return Err(InjectError::BadArgs);
        }
        if in_dim == 0 || out_dim == 0 {
            return Err(InjectError::Unsupported);
        }
        match kind {
            InjectKind::Bias | InjectKind::Steer => {
                if rows != 1 || rank != 1 || cols != out_dim || data.len() != out_dim {
                    return Err(InjectError::BadArgs);
                }
            }
            InjectKind::Film => {
                if rows != 2 || rank != 1 || cols != out_dim || data.len() != 2 * out_dim {
                    return Err(InjectError::BadArgs);
                }
            }
            InjectKind::LowRank => {
                if rank == 0
                    || rank > MAX_RANK
                    || rows != out_dim
                    || cols != in_dim
                    || data.len() != rank * in_dim + out_dim * rank
                {
                    return Err(InjectError::BadArgs);
                }
            }
        }
        let (bias, scale, shift, a, b) = match kind {
            InjectKind::Bias | InjectKind::Steer => (
                data.to_vec(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            InjectKind::Film => (
                Vec::new(),
                data[..out_dim].to_vec(),
                data[out_dim..].to_vec(),
                Vec::new(),
                Vec::new(),
            ),
            InjectKind::LowRank => {
                let (a, b) = data.split_at(rank * in_dim);
                (Vec::new(), Vec::new(), Vec::new(), a.to_vec(), b.to_vec())
            }
        };
        Ok(ModuleInjection {
            kind,
            gate,
            in_dim,
            out_dim,
            rank,
            bias,
            scale,
            shift,
            a,
            b,
        })
    }

    pub fn kind(&self) -> InjectKind {
        self.kind
    }

    pub fn gate(&self) -> f32 {
        self.gate
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// The payload in its canonical order (what the export format writes).
    pub fn payload(&self) -> Vec<f32> {
        let mut out = Vec::new();
        match self.kind {
            InjectKind::Bias | InjectKind::Steer => out.extend_from_slice(&self.bias),
            InjectKind::Film => {
                out.extend_from_slice(&self.scale);
                out.extend_from_slice(&self.shift);
            }
            InjectKind::LowRank => {
                out.extend_from_slice(&self.a);
                out.extend_from_slice(&self.b);
            }
        }
        out
    }

    /// Payload size in f32 elements.
    pub fn len(&self) -> usize {
        self.bias.len() + self.scale.len() + self.shift.len() + self.a.len() + self.b.len()
    }

    /// Whether `apply` would leave every float untouched.
    ///
    /// A zero gate is the trained start and the exact baseline; an all-zero
    /// payload is the same arithmetic with nothing to add, so it is treated
    /// the same way rather than rounding `y + 0`.
    pub fn identity(&self) -> bool {
        if self.gate == 0.0 {
            return true;
        }
        [&self.bias, &self.scale, &self.shift, &self.a, &self.b]
            .iter()
            .all(|v| v.iter().all(|f| *f == 0.0))
    }

    /// Materialize this delta into a dense affine module: `w` is
    /// `out_dim * in_dim` row-major and `b` is `out_dim`, both already holding
    /// the base weight (and a zero bias). The result is the same map `apply`
    /// computes, written out instead of run:
    /// - Bias/Steer: `w` unchanged, `b[o] += gate * bias[o]`;
    /// - Film: `w[o] *= 1 + gate * scale[o]`, `b[o] += gate * shift[o]`;
    /// - LowRank: `w += gate * B A`, `b` unchanged.
    ///
    /// Every entry is written in a fixed order, so the bytes are the same on
    /// every run and on every host with the same base.
    pub fn materialize_into(&self, w: &mut [f32], b: &mut [f32]) {
        debug_assert_eq!(w.len(), self.out_dim * self.in_dim);
        debug_assert_eq!(b.len(), self.out_dim);
        if self.identity() {
            return;
        }
        let g = self.gate;
        match self.kind {
            InjectKind::Bias | InjectKind::Steer => {
                for (o, v) in self.bias.iter().enumerate() {
                    b[o] += g * v;
                }
            }
            InjectKind::Film => {
                for o in 0..self.out_dim {
                    let scale = 1.0 + g * self.scale[o];
                    for j in 0..self.in_dim {
                        w[o * self.in_dim + j] *= scale;
                    }
                    b[o] += g * self.shift[o];
                }
            }
            InjectKind::LowRank => {
                for o in 0..self.out_dim {
                    for i in 0..self.rank {
                        let coef = g * self.b[o * self.rank + i];
                        if coef == 0.0 {
                            continue;
                        }
                        for j in 0..self.in_dim {
                            w[o * self.in_dim + j] += coef * self.a[i * self.in_dim + j];
                        }
                    }
                }
            }
        }
    }

    /// Add this delta to `n` rows: `x` is the module input (`n * in_dim`),
    /// `y` the module output (`n * out_dim`).
    ///
    /// Rows are independent: row `r` reads only `x[r]` and writes only
    /// `y[r]`, in a fixed arithmetic order (rank coordinates ascending, then
    /// input/output ascending), so the same payload gives the same bits on
    /// every run and no row can see another's delta.
    pub fn apply(&self, x: &[f32], y: &mut [f32], n: usize) {
        if self.identity() {
            return;
        }
        debug_assert_eq!(x.len(), n * self.in_dim);
        debug_assert_eq!(y.len(), n * self.out_dim);
        let g = self.gate;
        match self.kind {
            InjectKind::Bias | InjectKind::Steer => {
                for r in 0..n {
                    let row = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
                    for (o, b) in self.bias.iter().enumerate() {
                        row[o] += g * b;
                    }
                }
            }
            InjectKind::Film => {
                for r in 0..n {
                    let row = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
                    for o in 0..self.out_dim {
                        row[o] = row[o] * (1.0 + g * self.scale[o]) + g * self.shift[o];
                    }
                }
            }
            InjectKind::LowRank => {
                let rk = self.rank;
                // Fixed stack scratch: the apply path runs once per module per
                // token, so a heap allocation here would be paid in decode.
                let mut t = [0.0f32; MAX_RANK];
                for r in 0..n {
                    let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
                    for i in 0..rk {
                        let mut acc = 0.0f32;
                        for j in 0..self.in_dim {
                            acc += self.a[i * self.in_dim + j] * xr[j];
                        }
                        t[i] = acc;
                    }
                    let yr = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
                    for o in 0..self.out_dim {
                        let mut acc = 0.0f32;
                        for i in 0..rk {
                            acc += self.b[o * rk + i] * t[i];
                        }
                        yr[o] += g * acc;
                    }
                }
            }
        }
    }
}

type LayerSlots = [Option<ModuleInjection>; 4];

/// The payload and metadata of one handle's injection, without the journal.
#[derive(Clone, Default)]
struct InjectState {
    /// One slot array per layer; empty until the first set (the handle's
    /// layer count is passed on every mutation).
    layers: Vec<LayerSlots>,
    entries: usize,
    bytes: usize,
    digest: u64,
}

impl InjectState {
    fn identity(&self) -> bool {
        self.entries == 0
            || self
                .layers
                .iter()
                .all(|l| l.iter().flatten().all(|m| m.identity()))
    }

    fn get(&self, layer: usize, target: InjectTarget) -> Option<&ModuleInjection> {
        self.layers
            .get(layer)
            .and_then(|l| l[target.slot()].as_ref())
    }

    fn recompute(&mut self) {
        self.entries = 0;
        self.bytes = 0;
        for l in &self.layers {
            for m in l.iter().flatten() {
                self.entries += 1;
                self.bytes += m.len();
            }
        }
        self.digest = if self.identity() { 0 } else { digest_of(self) };
    }
}

/// FNV-1a over a canonical byte encoding, the same construction
/// `cross_fusion::digest` uses: a stable identity independent of the Rust
/// version's hash implementation.
fn digest_bytes(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn digest_f32(h: u64, v: f32) -> u64 {
    digest_bytes(h, &v.to_bits().to_le_bytes())
}

fn digest_of(state: &InjectState) -> u64 {
    let mut h = digest_bytes(0xcbf29ce484222325, b"rebar-injection-v1\0");
    h = digest_bytes(h, &(state.layers.len() as u64).to_le_bytes());
    for (li, slots) in state.layers.iter().enumerate() {
        for (ti, m) in slots.iter().enumerate() {
            let Some(m) = m else { continue };
            h = digest_bytes(h, &(li as u64).to_le_bytes());
            h = digest_bytes(h, &(ti as u64).to_le_bytes());
            h = digest_bytes(h, &(m.kind.as_u32() as u64).to_le_bytes());
            h = digest_f32(h, m.gate);
            for v in [m.in_dim, m.out_dim, m.rank] {
                h = digest_bytes(h, &(v as u64).to_le_bytes());
            }
            for chunk in [&m.bias, &m.scale, &m.shift, &m.a, &m.b] {
                for v in chunk {
                    h = digest_f32(h, *v);
                }
            }
        }
    }
    h
}

/// One handle's injection set: the current state plus the bounded journal of
/// states it replaced.
#[derive(Clone, Default)]
pub struct Injection {
    state: InjectState,
    journal: Vec<InjectState>,
    journal_bytes: usize,
}

impl Injection {
    pub fn new() -> Injection {
        Injection::default()
    }

    /// Whether `apply` would leave every float untouched.
    pub fn identity(&self) -> bool {
        self.state.identity()
    }

    /// Stable identity of everything `apply` reads, or 0 for the identity.
    /// Prefix-cache and snapshot tags mix this in; zero contributes no bytes
    /// so an untouched cache key is exactly what it was.
    pub fn digest(&self) -> u64 {
        if self.state.identity() {
            0
        } else {
            self.state.digest
        }
    }

    /// How many module deltas are installed (identity ones included).
    pub fn entries(&self) -> usize {
        self.state.entries
    }

    /// Payload size in f32 elements.
    pub fn bytes(&self) -> usize {
        self.state.bytes
    }

    /// How many states a rollback can still reach.
    pub fn journal_len(&self) -> usize {
        self.journal.len()
    }

    pub fn get(&self, layer: usize, target: InjectTarget) -> Option<&ModuleInjection> {
        self.state.get(layer, target)
    }

    /// Install or replace one module delta. `layers` is the handle's block
    /// count; a layer outside it is refused rather than resized into.
    pub fn set(
        &mut self,
        layers: usize,
        layer: usize,
        target: InjectTarget,
        module: ModuleInjection,
    ) -> Result<(), InjectError> {
        if layer >= layers || layers == 0 {
            return Err(InjectError::Unsupported);
        }
        let mut next_bytes = self.state.bytes;
        match self.state.get(layer, target) {
            Some(old) => next_bytes = next_bytes - old.len() + module.len(),
            None => next_bytes += module.len(),
        }
        if next_bytes > MAX_PAYLOAD {
            return Err(InjectError::TooLarge);
        }
        self.journal_push();
        self.state.layers.resize_with(layers, Default::default);
        self.state.layers[layer][target.slot()] = Some(module);
        self.state.recompute();
        Ok(())
    }

    /// Drop every delta. The journal keeps the state before the clear, so a
    /// rollback brings the set back.
    pub fn clear(&mut self) {
        if self.state.entries == 0 {
            return;
        }
        self.journal_push();
        self.state = InjectState::default();
    }

    /// Restore the state `steps` mutations back. Returns how many were
    /// restored (fewer than asked when the journal ran out).
    pub fn rollback(&mut self, steps: usize) -> usize {
        let mut done = 0;
        while done < steps {
            let Some(prev) = self.journal.pop() else {
                break;
            };
            self.journal_bytes -= prev.bytes;
            self.state = prev;
            done += 1;
        }
        done
    }

    fn journal_push(&mut self) {
        let bytes = self.state.bytes;
        if bytes > MAX_JOURNAL_BYTES {
            // A state too large to keep would double the memory of every
            // mutation; the journal stays empty instead and rollback reports
            // how little it could restore.
            return;
        }
        while self.journal_bytes + bytes > MAX_JOURNAL_BYTES
            || self.journal.len() >= MAX_JOURNAL_ENTRIES
        {
            let Some(old) = self.journal.first() else {
                break;
            };
            self.journal_bytes -= old.bytes;
            self.journal.remove(0);
        }
        self.journal_bytes += bytes;
        self.journal.push(self.state.clone());
    }

    /// Apply the delta for `(layer, target)` to a module's output.
    pub fn apply(&self, layer: usize, target: InjectTarget, x: &[f32], y: &mut [f32], n: usize) {
        if let Some(m) = self.state.get(layer, target) {
            m.apply(x, y, n);
        }
    }

    // -----------------------------------------------------------------
    // Export format (RBIJ v1)
    // -----------------------------------------------------------------

    /// Serialize the set as an RBIJ v1 checkpoint payload.
    ///
    /// Layout, all little-endian:
    /// ```text
    /// "RBIJ"  u32 version=1  u32 entries  u64 digest
    /// entries in (layer, target) order:
    ///   u32 layer  u32 target  u32 kind  f32 gate
    ///   u32 in_dim u32 out_dim u32 rank  u32 len
    ///   f32 payload[len]          (canonical order, see ModuleInjection)
    /// ```
    /// The digest is the same value [`digest`](Self::digest) returns, so a
    /// reader can refuse a file whose header and body disagree.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.state.bytes * 4);
        out.extend_from_slice(b"RBIJ");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.state.entries as u32).to_le_bytes());
        out.extend_from_slice(&self.digest().to_le_bytes());
        for (li, slots) in self.state.layers.iter().enumerate() {
            for (ti, m) in slots.iter().enumerate() {
                let Some(m) = m else { continue };
                let payload = m.payload();
                for v in [li as u32, ti as u32, m.kind.as_u32()] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&m.gate.to_le_bytes());
                for v in [
                    m.in_dim as u32,
                    m.out_dim as u32,
                    m.rank as u32,
                    payload.len() as u32,
                ] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for v in payload {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    /// Parse an RBIJ v1 payload and replace this set with it, after checking
    /// the header digest against the recomputed one.
    ///
    /// Like a set, an import is journalled: a caller can roll it back.
    pub fn decode(&mut self, bytes: &[u8], layers: usize) -> Result<(), String> {
        if bytes.len() < 20 || &bytes[..4] != b"RBIJ" {
            return Err("not an RBIJ payload".into());
        }
        let u32_at = |at: usize| -> Result<u32, String> {
            bytes
                .get(at..at + 4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                .ok_or_else(|| "truncated RBIJ header".to_string())
        };
        let version = u32_at(4)?;
        if version != 1 {
            return Err(format!("RBIJ version {version}, expected 1"));
        }
        let count = u32_at(8)? as usize;
        let digest = u64::from_le_bytes(
            bytes[12..20]
                .try_into()
                .map_err(|_| "truncated RBIJ digest")?,
        );
        let mut next = Injection::default();
        let mut at = 20usize;
        for _ in 0..count {
            if bytes.len() < at + 32 {
                return Err("truncated RBIJ entry".into());
            }
            let rd = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let layer = rd(at) as usize;
            let target = InjectTarget::from_u32(rd(at + 4))
                .ok_or_else(|| format!("RBIJ entry has unknown target {}", rd(at + 4)))?;
            let kind = InjectKind::from_u32(rd(at + 8))
                .ok_or_else(|| format!("RBIJ entry has unknown kind {}", rd(at + 8)))?;
            let gate = f32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap());
            let in_dim = rd(at + 16) as usize;
            let out_dim = rd(at + 20) as usize;
            let rank = rd(at + 24) as usize;
            let len = rd(at + 28) as usize;
            at += 32;
            let bytes_end = at
                .checked_add(len.checked_mul(4).ok_or("RBIJ length overflow")?)
                .ok_or("RBIJ length overflow")?;
            if bytes.len() < bytes_end {
                return Err("truncated RBIJ payload".into());
            }
            let mut data = Vec::with_capacity(len);
            for i in 0..len {
                data.push(f32::from_le_bytes(
                    bytes[at + 4 * i..at + 4 * i + 4].try_into().unwrap(),
                ));
            }
            at = bytes_end;
            let (rows, cols) = match kind {
                InjectKind::Bias | InjectKind::Steer => (1, out_dim),
                InjectKind::Film => (2, out_dim),
                InjectKind::LowRank => (out_dim, in_dim),
            };
            let module = ModuleInjection::new(kind, gate, &data, rows, rank, cols, in_dim, out_dim)
                .map_err(|e| format!("RBIJ entry {layer}/{}: {e:?}", target.name()))?;
            next.set(layers, layer, target, module)
                .map_err(|e| format!("RBIJ entry {layer}/{}: {e:?}", target.name()))?;
        }
        if at != bytes.len() {
            return Err(format!("{} trailing RBIJ bytes", bytes.len() - at));
        }
        if next.digest() != digest {
            return Err(format!(
                "RBIJ digest {digest:#x} does not match its body {:#x}",
                next.digest()
            ));
        }
        self.journal_push();
        self.state = next.state;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(
        kind: InjectKind,
        gate: f32,
        data: &[f32],
        rows: usize,
        rank: usize,
        cols: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> ModuleInjection {
        ModuleInjection::new(kind, gate, data, rows, rank, cols, in_dim, out_dim)
            .expect("valid module")
    }

    fn bias(gate: f32, out: usize) -> ModuleInjection {
        let data: Vec<f32> = (0..out).map(|i| (i as f32 + 1.0) * 0.125).collect();
        module(InjectKind::Bias, gate, &data, 1, 1, out, 4, out)
    }

    #[test]
    fn a_zero_gate_is_the_exact_identity() {
        let m = bias(0.0, 4);
        assert!(m.identity());
        let x = vec![0.0f32; 2 * 4];
        let mut y = vec![1.5f32, -2.0, 3.25, 0.5];
        let before = y.clone();
        m.apply(&x, &mut y, 1);
        assert_eq!(y, before, "a zero gate must not round the output");
        let mut inj = Injection::new();
        inj.set(2, 0, InjectTarget::Qkv, m).unwrap();
        assert_eq!(inj.digest(), 0, "identity contributes no cache identity");
    }

    #[test]
    fn a_zero_payload_is_the_exact_identity() {
        let m = module(InjectKind::Bias, 1.0, &[0.0; 4], 1, 1, 4, 4, 4);
        assert!(m.identity());
        let mut y = vec![1.0f32; 4];
        m.apply(&[0.0; 4], &mut y, 1);
        assert_eq!(y, vec![1.0; 4]);
    }

    #[test]
    fn bias_changes_the_output_and_only_its_rows() {
        let m = bias(1.0, 3);
        let x = vec![0.0f32; 8];
        // Two rows, three-wide output: row 0 gets the bias, row 1 starts at 0
        // and gets the same bias - never row 0's accumulated value.
        let mut y = vec![0.0f32; 6];
        m.apply(&x, &mut y, 2);
        assert_eq!(y, vec![0.125, 0.25, 0.375, 0.125, 0.25, 0.375]);
        let mut y2 = vec![0.0f32; 3];
        m.apply(&x[..4], &mut y2, 1);
        assert_eq!(y2, y[..3], "row 0 alone equals row 0 in the batch");
    }

    #[test]
    fn film_scales_then_shifts() {
        let out = 2usize;
        let data = [2.0f32, -1.0, 0.5, 4.0]; // scale then shift
        let m = module(InjectKind::Film, 0.5, &data, 2, 1, out, 3, out);
        let mut y = vec![1.0f32, 2.0];
        m.apply(&[0.0; 3], &mut y, 1);
        // y * (1 + 0.5 * scale) + 0.5 * shift
        assert_eq!(y, vec![1.0 * 2.0 + 0.25, 2.0 * 0.5 + 2.0]);
    }

    #[test]
    fn low_rank_matches_an_explicit_matrix_product() {
        let (in_dim, out_dim, rank) = (4usize, 3usize, 2usize);
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|i| (i as f32) * 0.25 - 1.0)
            .collect();
        let b: Vec<f32> = (0..out_dim * rank)
            .map(|i| (i as f32) * 0.5 - 0.75)
            .collect();
        let mut data = a.clone();
        data.extend_from_slice(&b);
        let m = module(
            InjectKind::LowRank,
            2.0,
            &data,
            out_dim,
            rank,
            in_dim,
            in_dim,
            out_dim,
        );
        let x: Vec<f32> = vec![0.5, -1.0, 2.0, 0.25];
        let mut y = vec![0.0f32; out_dim];
        m.apply(&x, &mut y, 1);
        // the reference: t = A x, y = gate * B t
        for o in 0..out_dim {
            let mut want = 0.0f32;
            for i in 0..rank {
                let mut t = 0.0f32;
                for j in 0..in_dim {
                    t += a[i * in_dim + j] * x[j];
                }
                want += b[o * rank + i] * t;
            }
            assert!(
                (y[o] - 2.0 * want).abs() < 1e-6,
                "row {o}: {} != {}",
                y[o],
                2.0 * want
            );
        }
    }

    /// Every kind is row-local: a batched call is the bit-exact
    /// concatenation of the same call on each row alone, with a different
    /// input and starting output per row so a row reading another row would
    /// show up immediately.
    #[test]
    fn every_kind_applies_row_by_row() {
        let (in_dim, out_dim, rank, n) = (3usize, 2usize, 2usize, 3usize);
        let a: Vec<f32> = (0..rank * in_dim).map(|i| (i as f32) * 0.3 - 0.7).collect();
        let b: Vec<f32> = (0..out_dim * rank)
            .map(|i| (i as f32) * 0.5 - 0.4)
            .collect();
        let mut low = a.clone();
        low.extend_from_slice(&b);
        let cases: [(InjectKind, Vec<f32>, usize, usize, usize); 3] = [
            (InjectKind::Bias, vec![0.25, -0.5], 1, 1, out_dim),
            (InjectKind::Film, vec![0.5, -0.25, 1.5, -2.0], 2, 1, out_dim),
            (InjectKind::LowRank, low, out_dim, rank, in_dim),
        ];
        let x: Vec<f32> = (0..n * in_dim).map(|i| (i as f32) * 0.4 - 1.0).collect();
        let y0: Vec<f32> = (0..n * out_dim).map(|i| (i as f32) * 0.1 + 0.2).collect();
        for (kind, data, rows, rk, cols) in cases {
            let m = module(kind, 1.25, &data, rows, rk, cols, in_dim, out_dim);
            let mut batched = y0.clone();
            m.apply(&x, &mut batched, n);
            for r in 0..n {
                let mut one = y0[r * out_dim..(r + 1) * out_dim].to_vec();
                m.apply(&x[r * in_dim..(r + 1) * in_dim], &mut one, 1);
                assert_eq!(
                    &batched[r * out_dim..(r + 1) * out_dim],
                    &one[..],
                    "{kind:?} row {r} differs from its solo call"
                );
            }
        }
    }

    /// Materialization is the same map `apply` runs, written out: the
    /// low-rank case is checked against an explicit product, and bias/film
    /// against the arithmetic their `apply` does.
    #[test]
    fn materialization_matches_apply() {
        let (in_dim, out_dim, rank) = (3usize, 2usize, 2usize);
        let a = [0.5f32, -1.0, 0.25, 2.0, 0.75, 0.5];
        let b = [1.0f32, -0.5, 0.25, 1.5];
        let mut low = a.to_vec();
        low.extend_from_slice(&b);
        let base_w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| i as f32 * 0.5 + 1.0)
            .collect();
        let x = [0.5f32, -1.5, 2.0];

        // LowRank: W + g * B A.
        let m = module(
            InjectKind::LowRank,
            1.5,
            &low,
            out_dim,
            rank,
            in_dim,
            in_dim,
            out_dim,
        );
        let mut w = base_w.clone();
        let mut bias = vec![0.0f32; out_dim];
        m.materialize_into(&mut w, &mut bias);
        assert_eq!(bias, vec![0.0; out_dim]);
        let mut y = vec![0.0f32; out_dim];
        m.apply(&x, &mut y, 1);
        for o in 0..out_dim {
            // `apply` starts from a zero output, so subtract the base term.
            let mut want = 0.0f32;
            for j in 0..in_dim {
                want += w[o * in_dim + j] * x[j];
            }
            let mut base = 0.0f32;
            for j in 0..in_dim {
                base += base_w[o * in_dim + j] * x[j];
            }
            assert!(
                (want - base - y[o]).abs() < 1e-6,
                "row {o}: {} != {}",
                want - base,
                y[o]
            );
            // The materialized row is the base plus the explicit product.
            for j in 0..in_dim {
                let mut delta = 0.0f32;
                for i in 0..rank {
                    delta += b[o * rank + i] * a[i * in_dim + j];
                }
                assert!((w[o * in_dim + j] - (base_w[o * in_dim + j] + 1.5 * delta)).abs() < 1e-6);
            }
        }

        // Film: row scale and output shift.
        let film = module(
            InjectKind::Film,
            0.5,
            &[2.0, -1.0, 0.5, 4.0],
            2,
            1,
            out_dim,
            in_dim,
            out_dim,
        );
        let mut w = base_w.clone();
        let mut bias = vec![0.0f32; out_dim];
        film.materialize_into(&mut w, &mut bias);
        for o in 0..out_dim {
            for j in 0..in_dim {
                assert_eq!(
                    w[o * in_dim + j],
                    base_w[o * in_dim + j] * (1.0 + 0.5 * [2.0, -1.0][o])
                );
            }
        }
        assert_eq!(bias, vec![0.25, 2.0]);

        // Bias: weights untouched, bias moved.
        let bm = module(
            InjectKind::Bias,
            2.0,
            &[1.0, -0.5],
            1,
            1,
            out_dim,
            in_dim,
            out_dim,
        );
        let mut w = base_w.clone();
        let mut bias = vec![0.0f32; out_dim];
        bm.materialize_into(&mut w, &mut bias);
        assert_eq!(w, base_w);
        assert_eq!(bias, vec![2.0, -1.0]);
    }

    #[test]
    fn shapes_are_validated_against_the_target() {
        let d = 4;
        assert!(ModuleInjection::new(InjectKind::Bias, 1.0, &[0.0; 4], 1, 1, 4, d, d).is_ok());
        assert!(ModuleInjection::new(InjectKind::Bias, 1.0, &[0.0; 3], 1, 1, 4, d, d).is_err());
        assert!(ModuleInjection::new(InjectKind::Bias, 1.0, &[0.0; 4], 2, 1, 4, d, d).is_err());
        assert!(ModuleInjection::new(InjectKind::Film, 1.0, &[0.0; 4], 2, 1, 4, d, d).is_err());
        assert!(ModuleInjection::new(InjectKind::Film, 1.0, &[0.0; 8], 2, 1, 4, d, d).is_ok());
        assert!(ModuleInjection::new(
            InjectKind::LowRank,
            1.0,
            &[0.0; 4 * 4 + 4 * 4],
            4,
            4,
            4,
            d,
            d
        )
        .is_ok());
        assert!(ModuleInjection::new(
            InjectKind::LowRank,
            1.0,
            &[0.0; 4 * 4 + 4 * 4],
            4,
            MAX_RANK + 1,
            4,
            d,
            d
        )
        .is_err());
        assert!(
            ModuleInjection::new(InjectKind::Bias, f32::NAN, &[0.0; 4], 1, 1, 4, d, d).is_err()
        );
        let mut bad = [0.0f32; 4];
        bad[2] = f32::INFINITY;
        assert!(ModuleInjection::new(InjectKind::Bias, 1.0, &bad, 1, 1, 4, d, d).is_err());
    }

    #[test]
    fn a_set_is_per_layer_and_per_target() {
        let mut inj = Injection::new();
        inj.set(3, 0, InjectTarget::Qkv, bias(1.0, 4)).unwrap();
        inj.set(3, 2, InjectTarget::W1, bias(1.0, 4)).unwrap();
        assert_eq!(inj.entries(), 2);
        assert!(inj.get(0, InjectTarget::Qkv).is_some());
        assert!(inj.get(2, InjectTarget::W1).is_some());
        assert!(inj.get(1, InjectTarget::Qkv).is_none());
        assert!(inj.get(0, InjectTarget::Out).is_none());
        assert!(
            inj.set(3, 3, InjectTarget::Out, bias(1.0, 4)).is_err(),
            "layer out of range"
        );
        assert_eq!(inj.entries(), 2);
    }

    #[test]
    fn the_digest_tracks_everything_apply_reads() {
        let mut a = Injection::new();
        a.set(2, 0, InjectTarget::Qkv, bias(1.0, 4)).unwrap();
        let digest = a.digest();
        assert_ne!(digest, 0);
        let mut same = Injection::new();
        same.set(2, 0, InjectTarget::Qkv, bias(1.0, 4)).unwrap();
        assert_eq!(digest, same.digest(), "digest must be deterministic");
        let mut regated = Injection::new();
        regated.set(2, 0, InjectTarget::Qkv, bias(0.5, 4)).unwrap();
        assert_ne!(digest, regated.digest(), "gate must be in the digest");
        let mut relocated = Injection::new();
        relocated
            .set(2, 1, InjectTarget::Qkv, bias(1.0, 4))
            .unwrap();
        assert_ne!(digest, relocated.digest(), "layer must be in the digest");
        let mut retargeted = Injection::new();
        retargeted
            .set(2, 0, InjectTarget::Out, bias(1.0, 4))
            .unwrap();
        assert_ne!(digest, retargeted.digest(), "target must be in the digest");
        let mut masked = Injection::new();
        masked.set(2, 0, InjectTarget::Qkv, bias(1.0, 4)).unwrap();
        masked.clear();
        assert_eq!(masked.digest(), 0);
    }

    #[test]
    fn the_journal_rolls_back_and_is_bounded() {
        let mut inj = Injection::new();
        for i in 0..(MAX_JOURNAL_ENTRIES + 3) {
            inj.set(1, 0, InjectTarget::Qkv, bias(1.0 + i as f32, 4))
                .unwrap();
        }
        assert_eq!(inj.journal_len(), MAX_JOURNAL_ENTRIES);
        let last = inj.digest();
        assert_eq!(inj.rollback(1), 1);
        assert_ne!(inj.digest(), last);
        assert_eq!(inj.rollback(100), MAX_JOURNAL_ENTRIES - 1);
        assert_eq!(inj.journal_len(), 0);
        assert_eq!(inj.rollback(1), 0);
    }

    #[test]
    fn the_payload_bound_is_enforced() {
        let mut inj = Injection::new();
        // A rank-64 delta on a 128-wide module is 2 * 128 * 64 = 16384 floats;
        // the bound is far larger, so force it with a fake large in_dim.
        let in_dim = MAX_PAYLOAD;
        let rank = 1;
        let data = vec![0.0f32; rank * in_dim + 4 * rank];
        let m = module(InjectKind::LowRank, 1.0, &data, 4, rank, in_dim, in_dim, 4);
        assert_eq!(
            inj.set(1, 0, InjectTarget::W1, m),
            Err(InjectError::TooLarge)
        );
        assert_eq!(inj.entries(), 0);
    }

    #[test]
    fn export_roundtrips() {
        let mut inj = Injection::new();
        inj.set(2, 0, InjectTarget::Qkv, bias(0.5, 4)).unwrap();
        inj.set(2, 1, InjectTarget::W1, bias(-1.0, 6)).unwrap();
        let bytes = inj.encode();
        assert_eq!(&bytes[..4], b"RBIJ");
        let mut back = Injection::new();
        back.decode(&bytes, 2).unwrap();
        assert_eq!(back.digest(), inj.digest());
        assert_eq!(back.entries(), inj.entries());
        assert_eq!(back.bytes(), inj.bytes());
        let mut corrupt = bytes.clone();
        let n = corrupt.len();
        corrupt[n - 1] ^= 0x40;
        let mut refuse = Injection::new();
        assert!(
            refuse.decode(&corrupt, 2).is_err(),
            "a changed payload must not verify"
        );
        let mut short = bytes.clone();
        short.truncate(bytes.len() - 1);
        assert!(Injection::new().decode(&short, 2).is_err());
    }

    #[test]
    fn export_import_keeps_the_journal() {
        let mut inj = Injection::new();
        inj.set(1, 0, InjectTarget::Qkv, bias(1.0, 4)).unwrap();
        let bytes = inj.encode();
        inj.clear();
        assert_eq!(inj.digest(), 0);
        inj.decode(&bytes, 1).unwrap();
        assert_ne!(inj.digest(), 0);
        assert_eq!(inj.rollback(1), 1);
        assert_eq!(inj.digest(), 0, "the import itself is journalled");
    }

    /// A golden fixture written by the Python exporter, when one is checked
    /// in: the Rust reader and the Python writer must agree on the layout and
    /// on the digest, or a checkpoint written on the training side could not
    /// be served here.
    #[test]
    fn matches_the_python_export_fixture() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/testdata/injection_v1.bin");
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let mut inj = Injection::new();
        inj.decode(&bytes, 3)
            .expect("the Python fixture must parse");
        assert_ne!(inj.digest(), 0);
        assert_eq!(inj.entries(), 3);
        // Re-encoding is the same canonical bytes the writer produced.
        assert_eq!(inj.encode(), bytes);
    }
}
