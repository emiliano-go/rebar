//! C ABI for the set-level tool selector (`toolset.rs`).
//!
//! The handle is opaque: `rb_toolset_new` returns a boxed
//! [`ToolSetIndex`], every other call borrows it, and `rb_toolset_free`
//! releases it exactly once.  All arrays are caller-owned; nothing is
//! retained across the boundary except the index itself.  Return codes are
//! `0` for success, `-1` for a bad argument (null pointer, short buffer or a
//! lying length) and `-2` for an internal failure; no panic crosses the ABI.

use crate::toolset::ToolSetIndex;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn bad(ptr: *const u8, len: usize) -> bool {
    len > 0 && ptr.is_null()
}

unsafe fn slice<'a>(ptr: *const u32, len: usize) -> Option<&'a [u32]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

unsafe fn slice_mut<'a>(ptr: *mut u32, len: usize) -> Option<&'a mut [u32]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

unsafe fn f32_mut<'a>(ptr: *mut f32, len: usize) -> Option<&'a mut [f32]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

unsafe fn handle<'a>(ptr: *mut ToolSetIndex) -> Option<&'a mut ToolSetIndex> {
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { &mut *ptr })
}

fn path_arg(ptr: *const u8, len: usize) -> Option<String> {
    if ptr.is_null() || len == 0 {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).ok().map(|s| s.to_string())
}

#[no_mangle]
pub extern "C" fn rb_toolset_new(
    dim: u32,
    buckets: u32,
    max_set: u32,
) -> *mut ToolSetIndex {
    let idx = ToolSetIndex::new(dim as usize, buckets as usize, max_set as usize);
    Box::into_raw(Box::new(idx))
}

/// Release an index.  A null pointer is a no-op; freeing the same handle
/// twice is caller error (the pointer is invalid after the first).
#[no_mangle]
pub unsafe extern "C" fn rb_toolset_free(ptr: *mut ToolSetIndex) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_intern_tool(
    ptr: *mut ToolSetIndex,
    tokens: *const u32,
    n_tokens: usize,
    out_id: *mut u32,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    if out_id.is_null() {
        return -1;
    }
    let Some(toks) = (unsafe { slice(tokens, n_tokens) }) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| {
        let id = idx.intern_tool(toks);
        unsafe { *out_id = id };
    })) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_add_hyperedge(
    ptr: *mut ToolSetIndex,
    tools: *const u32,
    n_tools: usize,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    let Some(set) = (unsafe { slice(tools, n_tools) }) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| idx.add_hyperedge(set))) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_add_example(
    ptr: *mut ToolSetIndex,
    query: *const u32,
    n_query: usize,
    menu: *const u32,
    n_menu: usize,
    gold: *const u32,
    n_gold: usize,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    let (Some(q), Some(m), Some(g)) = (
        unsafe { slice(query, n_query) },
        unsafe { slice(menu, n_menu) },
        unsafe { slice(gold, n_gold) },
    ) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| idx.add_example(q, m, g))) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_train(
    ptr: *mut ToolSetIndex,
    epochs: u32,
    lr: f32,
    seed: u64,
    beta: f32,
    l2: f32,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| {
        let r = idx.train(epochs, lr, seed, beta, l2);
        (r.updates, r.last_loss)
    })) {
        Ok(_) => 0,
        Err(_) => -2,
    }
}

/// `(tool, score)` for every menu tool, best joint-set evidence first.
#[no_mangle]
pub unsafe extern "C" fn rb_toolset_rank(
    ptr: *mut ToolSetIndex,
    query: *const u32,
    n_query: usize,
    menu: *const u32,
    n_menu: usize,
    k: u32,
    beam: u32,
    out_order: *mut u32,
    out_scores: *mut f32,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    let (Some(q), Some(m)) = (
        unsafe { slice(query, n_query) },
        unsafe { slice(menu, n_menu) },
    ) else {
        return -1;
    };
    let (Some(order), Some(scores)) = (
        unsafe { slice_mut(out_order, n_menu) },
        unsafe { f32_mut(out_scores, n_menu) },
    ) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| {
        let ranked = idx.rank(q, m, k.max(1) as usize, beam.max(1) as usize);
        for (i, (tool, score)) in ranked.iter().enumerate() {
            scores[i] = *score;
            order[i] = *tool;
        }
        ranked.len()
    })) {
        Ok(n) => n as i32,
        Err(_) => -2,
    }
}

/// Top `top_n` tool sets of size `k`, written flat into `out_sets`
/// (`k` entries per set) with their scores.  Returns the number of sets.
#[no_mangle]
pub unsafe extern "C" fn rb_toolset_select(
    ptr: *mut ToolSetIndex,
    query: *const u32,
    n_query: usize,
    menu: *const u32,
    n_menu: usize,
    k: u32,
    top_n: u32,
    out_sets: *mut u32,
    out_cap: usize,
    out_scores: *mut f32,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    let (Some(q), Some(m)) = (
        unsafe { slice(query, n_query) },
        unsafe { slice(menu, n_menu) },
    ) else {
        return -1;
    };
    let k = k.max(1) as usize;
    let top_n = top_n.max(1) as usize;
    if out_cap < k * top_n || out_scores.is_null() {
        return -1;
    }
    let Some(sets) = (unsafe { slice_mut(out_sets, out_cap) }) else {
        return -1;
    };
    let Some(scores) = (unsafe { f32_mut(out_scores, top_n) }) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| {
        let picked = idx.select(q, m, k, top_n);
        for (i, (set, score)) in picked.iter().enumerate() {
            scores[i] = *score;
            for (j, &t) in set.iter().enumerate() {
                sets[i * k + j] = t;
            }
        }
        picked.len()
    })) {
        Ok(n) => n as i32,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_score_set(
    ptr: *mut ToolSetIndex,
    query: *const u32,
    n_query: usize,
    set: *const u32,
    n_set: usize,
    out: *mut f32,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    if out.is_null() {
        return -1;
    }
    let (Some(q), Some(s)) = (
        unsafe { slice(query, n_query) },
        unsafe { slice(set, n_set) },
    ) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| {
        let score = idx.score_set(q, s);
        unsafe { *out = score };
    })) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

/// `(n_tools, n_hyperedges, n_examples)` into `out`.
#[no_mangle]
pub unsafe extern "C" fn rb_toolset_stats(
    ptr: *mut ToolSetIndex,
    out: *mut u32,
    cap: usize,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    let Some(buf) = (unsafe { slice_mut(out, cap) }) else {
        return -1;
    };
    if buf.len() < 3 {
        return -1;
    }
    buf[0] = idx.n_tools() as u32;
    buf[1] = idx.n_hyperedges().min(u32::MAX as u64) as u32;
    buf[2] = idx.n_examples() as u32;
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_save(
    ptr: *mut ToolSetIndex,
    path: *const u8,
    len: usize,
) -> i32 {
    let Some(idx) = (unsafe { handle(ptr) }) else {
        return -1;
    };
    let Some(path) = path_arg(path, len) else {
        return -1;
    };
    match catch_unwind(AssertUnwindSafe(|| idx.save(&path))) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => -2,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_toolset_load(path: *const u8, len: usize) -> *mut ToolSetIndex {
    let Some(path) = path_arg(path, len) else {
        return std::ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| ToolSetIndex::load(&path))) {
        Ok(Ok(idx)) => Box::into_raw(Box::new(idx)),
        _ => std::ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_roundtrip_scores_and_persists() {
        unsafe {
            let h = rb_toolset_new(16, 128, 4);
            assert!(!h.is_null());
            let a: [u32; 2] = [1, 2];
            let b: [u32; 3] = [3, 4, 5];
            let mut id_a = 0u32;
            let mut id_b = 0u32;
            assert_eq!(rb_toolset_intern_tool(h, a.as_ptr(), a.len(), &mut id_a), 0);
            assert_eq!(rb_toolset_intern_tool(h, b.as_ptr(), b.len(), &mut id_b), 0);
            let edge = [id_a, id_b];
            assert_eq!(rb_toolset_add_hyperedge(h, edge.as_ptr(), edge.len()), 0);
            let q = [1u32, 3, 9];
            let menu = [id_a, id_b];
            let gold = [id_a];
            assert_eq!(rb_toolset_add_example(
                h, q.as_ptr(), q.len(), menu.as_ptr(), menu.len(),
                gold.as_ptr(), gold.len()), 0);
            assert_eq!(rb_toolset_train(h, 4, 0.2, 1, 0.3, 0.0), 0);
            let mut score = 0f32;
            let set = [id_a, id_b];
            assert_eq!(rb_toolset_score_set(
                h, q.as_ptr(), q.len(), set.as_ptr(), set.len(), &mut score), 0);
            assert!(score.is_finite());
            let mut order = [0u32; 2];
            let mut scores = [0f32; 2];
            let got = rb_toolset_rank(h, q.as_ptr(), q.len(), menu.as_ptr(),
                                      menu.len(), 2, 4, order.as_mut_ptr(),
                                      scores.as_mut_ptr());
            assert_eq!(got, 2);
            let mut stats = [0u32; 3];
            assert_eq!(rb_toolset_stats(h, stats.as_mut_ptr(), 3), 0);
            assert_eq!(stats[0], 2);
            assert_eq!(stats[1], 1);
            assert_eq!(stats[2], 1);
            let dir = std::env::temp_dir().join(format!("rbset-ffi-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("m.bin");
            let raw = path.to_str().unwrap().as_bytes();
            assert_eq!(rb_toolset_save(h, raw.as_ptr(), raw.len()), 0);
            let h2 = rb_toolset_load(raw.as_ptr(), raw.len());
            assert!(!h2.is_null());
            let mut score2 = 0f32;
            assert_eq!(rb_toolset_score_set(
                h2, q.as_ptr(), q.len(), set.as_ptr(), set.len(), &mut score2), 0);
            assert!((score - score2).abs() < 1e-5);
            rb_toolset_free(h2);
            rb_toolset_free(h);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn abi_rejects_null_handles_and_lying_lengths() {
        unsafe {
            let mut id = 0u32;
            assert_eq!(rb_toolset_intern_tool(std::ptr::null_mut(), [1u32].as_ptr(), 1, &mut id), -1);
            let h = rb_toolset_new(8, 32, 3);
            assert_eq!(rb_toolset_intern_tool(h, std::ptr::null(), 4, &mut id), -1);
            assert_eq!(rb_toolset_score_set(h, std::ptr::null(), 2, std::ptr::null(), 1, std::ptr::null_mut()), -1);
            rb_toolset_free(h);
            rb_toolset_free(std::ptr::null_mut());
        }
    }
}
