//! One step after warm-up should not allocate: the decoder keeps its
//! scratch buffers, so only the logits vector a `step` returns is new.
//! The same holds for `step_all` and for a band-sized prefill call.
//!
//! A counting allocator is the only honest way to see this: timing would
//! also improve for reasons other than allocation, and a code read cannot
//! tell which `Vec` was actually reused. This test binary has a single
//! test, so nothing else allocates while the counter is armed.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use rebar_decoder::model::Decoder;

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_warm_decode_step_reuses_its_scratch() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    if !std::path::Path::new(path).exists() {
        eprintln!("skipping: {path} is not in this checkout");
        return;
    }
    // No worker pool: this test is about the step's own buffers, and pool
    // threads would allocate from their own stacks.
    std::env::set_var("RB_POOL", "0");
    // The packed GEMM path has its own workspace; this test is about the
    // decoder's scratch, so ask for the hand kernel.
    std::env::set_var("RB_GEMM", "0");
    let mut dec = Decoder::load(path).expect("load the shipped dump");
    let tok = [42u16];

    // Decode: one allocation per call, the returned row.
    for _ in 0..4 {
        let _ = dec.step(&tok);
    }
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..8 {
        let _ = dec.step(&tok);
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    let decode = after - before;

    // step_all: the same scratch, n rows in the returned vector.
    dec.reset();
    let four = [43u16; 4];
    for _ in 0..4 {
        let _ = dec.step_all(&four);
    }
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..4 {
        let _ = dec.step_all(&four);
    }
    let step_all = ALLOCS.load(Ordering::Relaxed) - before;

    // Prefill: a band-sized call. The tile clock is parked out of reach so
    // the bank's amortized growth does not blur the per-step count.
    dec.reset();
    dec.cfg.tile = 1 << 20;
    let wide = [44u16; 16];
    for _ in 0..3 {
        let _ = dec.step(&wide);
    }
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..4 {
        let _ = dec.step(&wide);
    }
    let prefill = ALLOCS.load(Ordering::Relaxed) - before;

    // Exactly one allocation per call: the logits vector handed back.
    // Anything more means a scratch buffer was rebuilt instead of reused.
    assert_eq!(decode, 8, "8 warm decode steps allocated {decode} times");
    assert_eq!(
        step_all, 4,
        "4 warm step_all calls allocated {step_all} times"
    );
    assert_eq!(prefill, 4, "4 warm prefill calls allocated {prefill} times");
}
