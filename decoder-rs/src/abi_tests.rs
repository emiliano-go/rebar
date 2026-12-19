use super::*;
use crate::model::Decoder;
use std::ffi::CString;
use std::ptr;

/// A tiny determinized grammar for the literals `templates`, with
/// termination legal at every literal's end. Returns the flat table the
/// ABI takes, kept alive by the caller.
pub(super) struct TestDfa {
    term: Vec<u8>,
    allowed: Vec<u8>,
    trans: Vec<u32>,
}

impl TestDfa {
    pub(super) fn literals(templates: &[&[u8]]) -> Self {
        // States: (template, position), position == len is terminal.
        let mut states: Vec<(usize, usize)> = Vec::new();
        for (ti, t) in templates.iter().enumerate() {
            for p in 0..=t.len() {
                states.push((ti, p));
            }
        }
        let index = |pair: (usize, usize)| states.iter().position(|&s| s == pair).unwrap();
        let n = states.len();
        let mut term = vec![0u8; n];
        let mut allowed = vec![0u8; n * 32];
        let mut trans = vec![NO_STATE; n * 256];
        for (sid, &(ti, p)) in states.iter().enumerate() {
            let t = templates[ti];
            if p == t.len() {
                term[sid] = 1;
                continue;
            }
            let b = t[p] as usize;
            allowed[sid * 32 + b / 8] |= 1 << (b % 8);
            trans[sid * 256 + b] = index((ti, p + 1)) as u32;
        }
        Self {
            term,
            allowed,
            trans,
        }
    }

    pub(super) fn table(&self) -> RbMaskDfa {
        RbMaskDfa {
            n_states: self.term.len(),
            start: 0,
            term: self.term.as_ptr(),
            allowed: self.allowed.as_ptr(),
            trans: self.trans.as_ptr(),
        }
    }

    fn allows(&self, sid: usize, b: usize) -> bool {
        self.allowed[sid * 32 + b / 8] & (1 << (b % 8)) != 0
    }
}

#[test]
pub(super) fn masked_greedy_follows_the_dfa_and_stops_at_termination() {
    let dfa = TestDfa::literals(&[b"ab", b"ac"]);
    let t = dfa.table();
    let mut row = [-100f32; VOCAB];
    row[255] = 50.0; // a byte outside the grammar is never proposed
    row[b'a' as usize] = 4.0;
    row[b'b' as usize] = 3.0;
    row[b'c' as usize] = 3.0;
    row[EOT] = -10.0;
    let mut rng = SplitMix64::new(1);
    let first = sample_masked_token(&row, 0.0, 1.0, &mut rng, &t, 0).unwrap();
    assert_eq!(first, b'a' as u16);
    let sid = dfa.trans[b'a' as usize] as usize;
    let second = sample_masked_token(&row, 0.0, 1.0, &mut rng, &t, sid).unwrap();
    assert_eq!(second, b'b' as u16);
    let end = dfa.trans[sid * 256 + b'b' as usize] as usize;
    // At a terminal state EOT is legal, and it is the greedy choice here.
    assert_eq!(
        sample_masked_token(&row, 0.0, 1.0, &mut rng, &t, end),
        Some(EOT as u16)
    );
}

#[test]
pub(super) fn masked_sampling_never_leaves_the_grammar() {
    let dfa = TestDfa::literals(&[b"add milk to my shopping list"]);
    let t = dfa.table();
    let mut row = [0f32; VOCAB];
    for i in 0..256 {
        row[i] = ((i * 37) % 23) as f32 * 0.1;
    }
    row[EOT] = -8.0;
    let mut rng = SplitMix64::new(11);
    let mut sid = 0usize;
    let mut out = Vec::new();
    for _ in 0..64 {
        let tok = sample_masked_token(&row, 1.3, 0.9, &mut rng, &t, sid).unwrap();
        if tok as usize == EOT || tok == 10 {
            break;
        }
        assert!(
            dfa.allows(sid, tok as usize),
            "byte {tok} not allowed at {sid}"
        );
        let next = dfa.trans[sid * 256 + tok as usize];
        assert_ne!(next, NO_STATE);
        sid = next as usize;
        out.push(tok as u8);
    }
    assert_eq!(out, b"add milk to my shopping list".to_vec());
}

/// The shipped arm's dump when the test runs from a full checkout. A
/// missing dump is a skip, not a failure: the arithmetic tests above do
/// not need it.
pub(super) fn dump_path() -> Option<String> {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    std::path::Path::new(p).exists().then(|| p.to_string())
}

pub(super) struct Handle(pub(super) *mut Decoder);
impl Drop for Handle {
    fn drop(&mut self) {
        rb_free(self.0);
    }
}

pub(super) fn open() -> Option<Handle> {
    let path = dump_path()?;
    let c = CString::new(path).unwrap();
    let d = rb_open(c.as_ptr());
    assert!(!d.is_null(), "rb_open refused the shipped dump");
    Some(Handle(d))
}

pub(super) fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best
}

pub(super) fn argmax_masked(row: &[f32], mask: &[u8]) -> usize {
    let mut best = usize::MAX;
    for i in 0..row.len() {
        if mask[i] != 0 && (best == usize::MAX || row[i] > row[best]) {
            best = i;
        }
    }
    best
}

pub(super) fn logprob(row: &[f32], i: usize) -> f32 {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&v| ((v - m) as f64).exp()).sum();
    ((row[i] - m) as f64 - sum.ln()) as f32
}

pub(super) fn logprob_masked(row: &[f32], i: usize, mask: &[u8]) -> f32 {
    let m = row
        .iter()
        .enumerate()
        .filter(|(j, _)| mask[*j] != 0)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row
        .iter()
        .enumerate()
        .filter(|(j, _)| mask[*j] != 0)
        .map(|(_, &v)| ((v - m) as f64).exp())
        .sum();
    ((row[i] - m) as f64 - sum.ln()) as f32
}

#[test]
pub(super) fn sample_temperature_zero_is_argmax_and_specials_are_not_proposals() {
    let mut row = [-100f32; VOCAB];
    row[42] = 5.0;
    row[EOT] = 3.0;
    row[257] = 100.0;
    let mut rng = SplitMix64::new(9);
    assert_eq!(sample_token(&row, 0.0, 1.0, &mut rng), 42);
    assert_eq!(sample_token(&row, 0.7, 1.0, &mut rng), 42);
}

#[test]
pub(super) fn sample_is_deterministic_per_seed_and_seed_sensitive() {
    let mut row = [0f32; VOCAB];
    for i in 0..256 {
        row[i] = (i % 17) as f32 * 0.25;
    }
    row[EOT] = -5.0;
    let draw = |seed: u64| {
        let mut rng = SplitMix64::new(seed);
        (0..16)
            .map(|_| sample_token(&row, 0.8, 0.95, &mut rng))
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(1234), draw(1234));
    assert_ne!(draw(1234), draw(1235));
}

#[test]
pub(super) fn top_p_one_keeps_the_whole_distribution() {
    let mut row = [-100f32; VOCAB];
    row[10] = 2.0;
    row[20] = 1.0;
    row[30] = 0.5;
    let full = sample_weights(&row, 1.0, 1.0).unwrap();
    assert!(full[10] > 0.0 && full[20] > 0.0 && full[30] > 0.0);
    let cut = sample_weights(&row, 1.0, 0.5).unwrap();
    assert!(cut[10] > 0.0);
    assert_eq!(cut[20], 0.0);
    assert_eq!(cut[30], 0.0);
}

#[test]
pub(super) fn step_all_matches_repeated_step() {
    let (Some(d1), Some(d2)) = (open(), open()) else {
        return;
    };
    let toks = [32u16, 33, 34, 35, 36];
    let n = toks.len();
    let mut all = vec![0f32; n * VOCAB];
    assert_eq!(rb_step_all(d1.0, toks.as_ptr(), n, all.as_mut_ptr()), 0);
    for i in 0..n {
        let mut row = vec![0f32; VOCAB];
        assert_eq!(
            rb_step(d2.0, toks[i..i + 1].as_ptr(), 1, row.as_mut_ptr()),
            0
        );
        let got = &all[i * VOCAB..(i + 1) * VOCAB];
        let worst = got
            .iter()
            .zip(&row)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 5e-2, "row {i}: worst |a-b| {worst}");
        assert_eq!(argmax(got), argmax(&row), "row {i}: argmax differs");
    }
    assert_eq!(rb_position(d1.0), rb_position(d2.0));
}

#[test]
pub(super) fn step_all_checks_arguments_and_edges() {
    let mut out = vec![0f32; 64 * VOCAB];
    let one = [1u16];
    assert_eq!(
        rb_step_all(ptr::null_mut(), one.as_ptr(), 1, out.as_mut_ptr()),
        1
    );
    let Some(d) = open() else { return };
    assert_eq!(rb_step_all(d.0, one.as_ptr(), 0, out.as_mut_ptr()), 1);
    assert_eq!(rb_step_all(d.0, ptr::null(), 1, out.as_mut_ptr()), 1);
    assert_eq!(rb_step_all(d.0, one.as_ptr(), 1, ptr::null_mut()), 1);
    // Fill most of the first tile, then ask for two more positions.
    let fill = [1u16; 63];
    assert_eq!(rb_step(d.0, fill.as_ptr(), 63, out.as_mut_ptr()), 0);
    let two = [2u16; 2];
    assert_eq!(rb_step_all(d.0, two.as_ptr(), 2, out.as_mut_ptr()), 2);
}

#[test]
pub(super) fn oversized_calls_are_refused_before_the_forward() {
    let Some(d) = open() else { return };
    let band = unsafe { (*d.0).cfg.band };
    let toks = vec![1u16; band + 1];
    let mut out = vec![0f32; (band + 1) * VOCAB];
    let before = rb_position(d.0);
    assert_eq!(
        rb_step_all(d.0, toks.as_ptr(), band + 1, out.as_mut_ptr()),
        1,
        "a call longer than one band is a bad argument, not a forward"
    );
    let mut tok = 0u16;
    let mut lp = 0f32;
    assert_eq!(
        rb_step_pick(d.0, toks.as_ptr(), band + 1, ptr::null(), &mut tok, &mut lp),
        1
    );
    assert_eq!(
        rb_position(d.0),
        before,
        "a refused call advanced the decoder"
    );
}

/// Advance `d` over `toks` the way the Python stepper does: one call per
/// band/tile segment. The last call's row is written to `row`.
pub(super) fn step_banded(d: *mut Decoder, toks: &[u16], row: &mut [f32]) {
    let band = unsafe { (*d).cfg.band };
    let tile = unsafe { (*d).cfg.tile };
    let mut i = 0;
    while i < toks.len() {
        let pos = rb_position(d) as usize;
        let room = (band - pos % band).min(tile - pos % tile);
        let j = (i + room).min(toks.len());
        assert_eq!(rb_step(d, toks[i..j].as_ptr(), j - i, row.as_mut_ptr()), 0);
        i = j;
    }
}

#[test]
pub(super) fn prefill_matches_banded_step_exactly() {
    let (Some(d1), Some(d2)) = (open(), open()) else {
        return;
    };
    // Longer than a tile and than a band, so the internal split runs.
    let toks: Vec<u16> = (0..150).map(|i| (32 + (i * 7) % 200) as u16).collect();
    let mut batched = vec![0f32; VOCAB];
    assert_eq!(
        rb_prefill(d1.0, toks.as_ptr(), toks.len(), batched.as_mut_ptr()),
        0
    );
    let mut banded = vec![0f32; VOCAB];
    step_banded(d2.0, &toks, &mut banded);
    // Same step_into calls in the same order: bit-exact, not merely close.
    assert_eq!(batched, banded, "prefill row differs from banded steps");
    assert_eq!(rb_position(d1.0), rb_position(d2.0));
    // The carried state (KV ring, tile clock, memories) must match too:
    // the next byte's row is the cheapest probe of all of it.
    let one = [7u16];
    let (mut a, mut b) = (vec![0f32; VOCAB], vec![0f32; VOCAB]);
    assert_eq!(rb_step(d1.0, one.as_ptr(), 1, a.as_mut_ptr()), 0);
    assert_eq!(rb_step(d2.0, one.as_ptr(), 1, b.as_mut_ptr()), 0);
    assert_eq!(a, b, "prefill left different carried state");
}

#[test]
pub(super) fn prefill_checks_arguments_and_spans_tiles() {
    let one = [1u16];
    let mut out = vec![0f32; VOCAB];
    assert_eq!(
        rb_prefill(ptr::null_mut(), one.as_ptr(), 1, out.as_mut_ptr()),
        1
    );
    let Some(d) = open() else { return };
    assert_eq!(rb_prefill(d.0, one.as_ptr(), 0, out.as_mut_ptr()), 1);
    assert_eq!(rb_prefill(d.0, ptr::null(), 1, out.as_mut_ptr()), 1);
    assert_eq!(rb_prefill(d.0, one.as_ptr(), 1, ptr::null_mut()), 1);
    // Three tiles' worth in one call: the entry point rb_step refuses.
    let toks = vec![2u16; 150];
    assert_eq!(
        rb_prefill(d.0, toks.as_ptr(), toks.len(), out.as_mut_ptr()),
        0
    );
    assert_eq!(rb_position(d.0), 150);
}

#[test]
pub(super) fn prefill_pick_matches_banded_pick() {
    let (Some(d1), Some(d2)) = (open(), open()) else {
        return;
    };
    let toks: Vec<u16> = (0..140).map(|i| (40 + (i * 5) % 180) as u16).collect();
    let mut mask = vec![0u8; VOCAB];
    for b in 32..128 {
        mask[b] = 1;
    }
    let (mut tok1, mut lp1) = (0u16, 0f32);
    assert_eq!(
        rb_prefill_pick(
            d1.0,
            toks.as_ptr(),
            toks.len(),
            mask.as_ptr(),
            &mut tok1,
            &mut lp1
        ),
        0
    );
    let mut row = vec![0f32; VOCAB];
    step_banded(d2.0, &toks, &mut row);
    let (tok2, lp2) = model::pick_token(&row, Some(&mask));
    assert_eq!((tok1, lp1), (tok2 as u16, lp2));
}

#[test]
pub(super) fn band_edge_is_refused() {
    let Some(d) = open() else { return };
    // The shipped geometry has band == tile; shrink the band so the band
    // check is the one that fires (16 + 17 fits the tile, not the band).
    unsafe { (*d.0).cfg.band = 32 };
    let mut out = vec![0f32; VOCAB];
    let first = [3u16; 16];
    assert_eq!(rb_step(d.0, first.as_ptr(), 16, out.as_mut_ptr()), 0);
    let second = [4u16; 17];
    assert_eq!(rb_step(d.0, second.as_ptr(), 17, out.as_mut_ptr()), 2);
    // The refused call did not advance. Reaching the band edge exactly
    // (t = 32) is allowed, and a new band starts there.
    assert_eq!(rb_step(d.0, first.as_ptr(), 16, out.as_mut_ptr()), 0);
}

#[test]
pub(super) fn step_pick_matches_scalar_reference() {
    let (Some(d1), Some(d2), Some(d3)) = (open(), open(), open()) else {
        return;
    };
    let toks = [40u16, 41, 42];
    let mut all = vec![0f32; toks.len() * VOCAB];
    assert_eq!(
        rb_step_all(d1.0, toks.as_ptr(), toks.len(), all.as_mut_ptr()),
        0
    );
    let row = &all[(toks.len() - 1) * VOCAB..];

    let mut tok = 0u16;
    let mut lp = 0f32;
    assert_eq!(
        rb_step_pick(
            d2.0,
            toks.as_ptr(),
            toks.len(),
            ptr::null(),
            &mut tok,
            &mut lp
        ),
        0
    );
    assert_eq!(tok as usize, argmax(row));
    assert!((lp - logprob(row, tok as usize)).abs() < 1e-3, "{lp}");

    let best = argmax(row);
    let mut mask = [1u8; VOCAB];
    mask[best] = 0;
    let mut tok2 = 0u16;
    let mut lp2 = 0f32;
    assert_eq!(
        rb_step_pick(
            d3.0,
            toks.as_ptr(),
            toks.len(),
            mask.as_ptr(),
            &mut tok2,
            &mut lp2
        ),
        0
    );
    assert_ne!(tok2 as usize, best);
    assert_eq!(tok2 as usize, argmax_masked(row, &mask));
    assert!((lp2 - logprob_masked(row, tok2 as usize, &mask)).abs() < 1e-3);

    // An all-zero mask is refused before the decoder advances.
    let before = rb_position(d3.0);
    let zero = [0u8; VOCAB];
    assert_eq!(
        rb_step_pick(
            d3.0,
            toks.as_ptr(),
            toks.len(),
            zero.as_ptr(),
            &mut tok2,
            &mut lp2
        ),
        1
    );
    assert_eq!(rb_position(d3.0), before);
    // The probability output is optional.
    assert_eq!(
        rb_step_pick(
            d1.0,
            toks[..1].as_ptr(),
            1,
            ptr::null(),
            &mut tok2,
            ptr::null_mut()
        ),
        0
    );
}

#[test]
pub(super) fn sample_ffi_replays_a_seed_and_respects_its_bounds() {
    let (Some(d1), Some(d2), Some(d3)) = (open(), open(), open()) else {
        return;
    };
    let prompt = [EOT as u16, 32, 33, 34, 35];
    let opts = RbSampleOpts {
        temperature: 0.8,
        top_p: 0.9,
        seed: 7,
        max_new: 16,
    };
    let mut a = [0u16; 16];
    let mut b = [0u16; 16];
    let mut c = [0u16; 16];
    let (mut la, mut lb, mut lc) = (0usize, 0usize, 0usize);
    assert_eq!(
        rb_sample(
            d1.0,
            prompt.as_ptr(),
            prompt.len(),
            &opts,
            a.as_mut_ptr(),
            &mut la
        ),
        0
    );
    assert_eq!(
        rb_sample(
            d2.0,
            prompt.as_ptr(),
            prompt.len(),
            &opts,
            b.as_mut_ptr(),
            &mut lb
        ),
        0
    );
    assert_eq!(la, lb);
    assert_eq!(&a[..la], &b[..lb]);
    assert!(la > 0 && la <= opts.max_new);
    assert!(a[..la].iter().all(|&t| t < EOT as u16));

    let other = RbSampleOpts { seed: 8, ..opts };
    assert_eq!(
        rb_sample(
            d3.0,
            prompt.as_ptr(),
            prompt.len(),
            &other,
            c.as_mut_ptr(),
            &mut lc
        ),
        0
    );
    assert_ne!(&a[..la], &c[..lc], "a different seed drew the same ids");

    // Zero work is a successful empty call; invalid options are refused.
    let mut len = 99usize;
    let empty = RbSampleOpts { max_new: 0, ..opts };
    assert_eq!(
        rb_sample(
            d1.0,
            prompt.as_ptr(),
            prompt.len(),
            &empty,
            a.as_mut_ptr(),
            &mut len
        ),
        0
    );
    assert_eq!(len, 0);
    let bad = RbSampleOpts {
        temperature: -1.0,
        ..opts
    };
    assert_eq!(
        rb_sample(
            d1.0,
            prompt.as_ptr(),
            prompt.len(),
            &bad,
            a.as_mut_ptr(),
            &mut len
        ),
        1
    );
    assert_eq!(
        rb_sample(
            d1.0,
            prompt.as_ptr(),
            prompt.len(),
            &opts,
            a.as_mut_ptr(),
            ptr::null_mut()
        ),
        1
    );
}
