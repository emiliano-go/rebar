//! Decoder methods extracted from model.rs.
use super::*;

impl Decoder {
    pub fn reset(&mut self) {
        // Slots past `n` hold nothing a read can see: writes start at ring0
        // and advance with n, and this sets ring0 back to 0 below. So when no
        // byte has been decoded since the last reset the rings are already as
        // empty as this loop would make them - and at load they are fresh
        // zero pages, which clearing would fault in (270 MB here).
        let written = self.st.n;
        self.st.t = 0;
        self.st.n = 0;
        self.st.k0 = 0;
        self.st.ring0 = 0;
        self.st.bank.clear();
        self.st.ptr_keys.clear();
        self.st.ptr_ids.clear();
        self.copy_state.reset();
        self.eng_hist.clear();
        self.st.conv_buf.iter_mut().for_each(|x| *x = 0.0);
        if let Some(ix) = self.index.as_mut() {
            // The table is trained state: a reset puts back what was loaded,
            // not an empty index, or the first decode would run blind.
            ix.st = ix.base.clone();
            ix.hist.clear();
            ix.tile_keys.clear();
            ix.pending = None;
        }
        self.st.read_vec.iter_mut().for_each(|x| *x = 0.0);
        if written > 0 {
            for l in 0..self.cfg.layers {
                self.st.k[l].iter_mut().for_each(|x| *x = 0.0);
                self.st.v[l].iter_mut().for_each(|x| *x = 0.0);
                self.st.tile_sums[l].iter_mut().for_each(|x| *x = 0.0);
            }
            for mem in self.st.mems.iter_mut() {
                mem.iter_mut().for_each(|x| *x = 0.0);
            }
        }
        self.st.tile_n = 0;
    }

    pub(super) fn visible_from(&self, t: usize) -> usize {
        let cfg = self.cfg;
        let t_off = (t / cfg.tile) * cfg.tile;
        let anchor = t_off + cfg.band * ((t - t_off) / cfg.band);
        anchor.saturating_sub(cfg.window)
    }

    pub fn position(&self) -> usize {
        self.st.t
    }

    /// The window this process is actually running, so a caller can compare it
    /// with what it believes it configured instead of assuming agreement.
    pub fn window(&self) -> usize {
        self.cfg.window
    }

    /// What this build/handle can do, as a bitset: 1 wide arithmetic,
    /// 2 worker pool, 4 exact bank, 8 slow memory, 16 MoE pool, 32 shared
    /// RoPE, 64 packed GEMM, 128 grouped MoE, 256 pointer head loaded,
    /// 512 inference-time thinking supported, 1024 copy gate loaded,
    /// 2048 persistent index loaded, 4096 engram loaded, 8192 summarised
    /// carry configured, 16384 ConvByte-Stem loaded. Capability is not
    /// activation: see `copy_active`/`index_active`/`engram_active`/
    /// `conv_stem_active` for what the caller switched on.
    pub fn features(&self) -> u32 {
        let mut f = 0u32;
        if lanes() {
            f |= 1;
        }
        if self.exec.is_some() {
            f |= 2;
        }
        if self.blocks.iter().any(|b| b.sq.is_some()) {
            f |= 4;
        }
        if self.slow.is_some() {
            f |= 8;
        }
        if self.pool.is_some() {
            f |= 16;
        }
        if self.rope_shared {
            f |= 32;
        }
        if self.gemm {
            f |= 64;
        }
        if self.pool_group {
            f |= 128;
        }
        if self.ptr.is_some() {
            f |= FEATURE_POINTER;
        }
        if self.copy_gate.is_some() {
            f |= FEATURE_COPY_GATE;
        }
        if self.index.is_some() {
            f |= FEATURE_INDEX;
        }
        if self.engram.is_some() || self.res_engram.is_some() {
            f |= FEATURE_ENGRAM;
        }
        if self.cfg.summary_tiles > 0 {
            f |= FEATURE_SUMMARIES;
        }
        if self.conv_stem.is_some() {
            f |= FEATURE_CONV_STEM;
        }
        f |= FEATURE_THINK;
        f
    }

    /// Whether the optional think feature is switched on for this handle.
    /// The configuration itself (`rb_set_think`) persists while it is off.
    pub fn think_active(&self) -> bool {
        self.active_features & FEATURE_THINK != 0
    }

    /// Whether the pointer head is loaded and switched on.
    pub fn pointer_active(&self) -> bool {
        self.active_features & FEATURE_POINTER != 0 && self.ptr.is_some()
    }

    /// Whether the copy gate is loaded and switched on.
    pub fn copy_active(&self) -> bool {
        self.active_features & FEATURE_COPY_GATE != 0 && self.copy_gate.is_some()
    }

    /// Whether the persistent index is loaded and switched on.
    pub fn index_active(&self) -> bool {
        self.active_features & FEATURE_INDEX != 0 && self.index.is_some()
    }

    /// Whether the engram prior is loaded and switched on.
    pub fn engram_active(&self) -> bool {
        self.active_features & FEATURE_ENGRAM != 0
            && (self.engram.is_some() || self.res_engram.is_some())
    }

    /// The features currently switched on (not the capability mask).
    pub fn active_feature_mask(&self) -> u32 {
        self.active_features
    }

    /// Whether f16 mode kept the f32 masters it converted.
    pub fn masters_kept(&self) -> bool {
        self.masters_kept
    }

    /// Whether the summarised carry is configured and switched on.
    pub fn summaries_active(&self) -> bool {
        self.active_features & FEATURE_SUMMARIES != 0 && self.cfg.summary_tiles > 0
    }

    /// Whether the ConvByte-Stem is loaded and switched on.
    pub fn conv_stem_active(&self) -> bool {
        self.active_features & FEATURE_CONV_STEM != 0 && self.conv_stem.is_some()
    }

    /// The index table's slot count, for the ABI's geometry tag.
    pub fn index_table_size(&self) -> usize {
        self.index.as_ref().map(|ix| ix.size).unwrap_or(0)
    }

    /// (key order, ways, value mode, value width) for the ABI's geometry tag.
    /// A handle without an index reports the configured geometry and a zero
    /// width, so two handles that would interpret a snapshot's table
    /// differently never compare equal.
    pub fn index_geometry(&self) -> (usize, usize, IndexVal, usize) {
        match self.index.as_ref() {
            Some(ix) => (ix.order, ix.ways, ix.val, ix.vw),
            None => (
                self.cfg.key_order,
                self.cfg.index_ways,
                self.cfg.index_val,
                0,
            ),
        }
    }

    /// Replace the active optional-feature mask. Only bits >= 256 are
    /// considered; unknown future bits are kept for later stages.
    ///
    /// A feature that changes state is reset with its bit, so a stream that
    /// was paused while it was off resumes clean instead of reading the stale
    /// history it kept. Applied in a fixed order (summaries, pointer, copy,
    /// index, engram, conv stem); the think configuration and the mask itself
    /// survive.
    pub fn set_features(&mut self, mask: u32) {
        let new = mask & 0xffff_ff00;
        let changed = self.active_features ^ new;
        self.active_features = new;
        if changed == 0 {
            return;
        }
        // The summarised carry is a compressed ring: once a tile close has
        // pooled it there is no way back to the uncompressed KV, so any change
        // of this bit restarts the session. `reset` also clears the other
        // features' state, so the remaining steps would be redundant.
        if changed & FEATURE_SUMMARIES != 0 {
            self.reset();
            return;
        }
        if changed & FEATURE_POINTER != 0 {
            self.st.ptr_keys.clear();
            self.st.ptr_ids.clear();
        }
        if changed & FEATURE_COPY_GATE != 0 {
            self.copy_state.reset();
        }
        if changed & FEATURE_INDEX != 0 {
            if let Some(ix) = self.index.as_mut() {
                // Back to the loaded table, sharing its pages until a store.
                ix.st = ix.base.clone();
                ix.hist.clear();
                ix.tile_keys.clear();
                ix.pending = None;
            }
        }
        if changed & FEATURE_ENGRAM != 0 {
            self.eng_hist.clear();
        }
        if changed & FEATURE_CONV_STEM != 0 {
            self.st.conv_buf.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    /// Validate and install a think configuration. Returns false (leaving the
    /// old configuration in place) for an invalid mode, steps, anchor or
    /// damped-layer window.
    pub fn set_think(&mut self, mode: i32, steps: u32, anchor: f32, lo: i32, hi: i32) -> bool {
        match resolve_think(self.cfg.layers, mode, steps, anchor, lo, hi) {
            Some(cfg) => {
                self.think = cfg;
                true
            }
            None => false,
        }
    }

    pub fn think(&self) -> ThinkCfg {
        self.think
    }
}
