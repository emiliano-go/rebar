use std::ffi::{c_char, CStr};

use crate::model::Decoder;
use crate::prefix_cache;

// ---------------------------------------------------------------------------
// Prefix-snapshot cache ABI
// ---------------------------------------------------------------------------

pub(crate) fn cstr_string(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Open a prefix cache. `dir` may be null for a memory-only cache.
/// `fingerprint` names the model weights (null is the empty fingerprint, so
/// callers should pass the checkpoint identity); `page_size` 0 selects
/// [`prefix_cache::DEFAULT_PAGE_SIZE`]. `max_bytes`/`max_disk_bytes` are caps,
/// with 0 meaning unbounded. Returns null if the directory cannot be created
/// or the page size is out of range.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_open(
    dir: *const c_char,
    fingerprint: *const c_char,
    max_bytes: usize,
    max_disk_bytes: u64,
    page_size: usize,
) -> *mut prefix_cache::PrefixCache {
    let dir = cstr_string(dir);
    let page_size = if page_size == 0 {
        prefix_cache::DEFAULT_PAGE_SIZE
    } else {
        page_size
    };
    let root = if dir.is_empty() {
        None
    } else {
        Some(std::path::Path::new(&dir))
    };
    match prefix_cache::PrefixCache::open(
        root,
        &cstr_string(fingerprint),
        max_bytes,
        max_disk_bytes,
        page_size,
    ) {
        Ok(c) => Box::into_raw(Box::new(c)),
        Err(e) => {
            eprintln!("rb_prefix_cache_open: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Release a cache from [`rb_prefix_cache_open`]. Null is a no-op.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_free(c: *mut prefix_cache::PrefixCache) {
    if c.is_null() {
        return;
    }
    unsafe { drop(Box::from_raw(c)) };
}

/// Snapshot the handle's state under `tokens` for one tenant
/// (`org`/`owner`/`scope`, null treated as empty). Returns 0 on success, 1 if
/// the handle is not exactly at the end of the prefix, 3 on a disk write
/// failure and 4 if the snapshot could not be decoded back.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_put(
    c: *mut prefix_cache::PrefixCache,
    d: *mut Decoder,
    org: *const c_char,
    owner: *const c_char,
    scope: *const c_char,
    tokens: *const u16,
    n: usize,
) -> i32 {
    if c.is_null() || d.is_null() || (n > 0 && tokens.is_null()) {
        return 1;
    }
    if n > 0 && (tokens as usize) % std::mem::align_of::<u16>() != 0 {
        return 1;
    }
    let toks: &[u16] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(tokens, n) }
    };
    let tenant =
        prefix_cache::TenantTag::of(&cstr_string(org), &cstr_string(owner), &cstr_string(scope));
    let cache = unsafe { &*c };
    let dec = unsafe { &*d };
    match cache.put(dec, tenant, toks) {
        Ok(()) => 0,
        Err(prefix_cache::PutError::PositionMismatch) => 1,
        Err(prefix_cache::PutError::Storage) => 3,
        Err(prefix_cache::PutError::Decode) => 4,
    }
}

/// Restore the cached state for this tenant and token prefix into `d`.
/// Returns 0 on a hit, 1 on a miss (absent, evicted or corrupt) and 2 when an
/// entry exists but does not match this request (prefix length, position or
/// geometry); the handle is untouched unless the return is 0.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_get(
    c: *mut prefix_cache::PrefixCache,
    d: *mut Decoder,
    org: *const c_char,
    owner: *const c_char,
    scope: *const c_char,
    tokens: *const u16,
    n: usize,
) -> i32 {
    if c.is_null() || d.is_null() || (n > 0 && tokens.is_null()) {
        return 1;
    }
    if n > 0 && (tokens as usize) % std::mem::align_of::<u16>() != 0 {
        return 1;
    }
    let toks: &[u16] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(tokens, n) }
    };
    let tenant =
        prefix_cache::TenantTag::of(&cstr_string(org), &cstr_string(owner), &cstr_string(scope));
    let cache = unsafe { &*c };
    let dec = unsafe { &mut *d };
    match cache.get(dec, tenant, toks) {
        prefix_cache::GetOutcome::Hit => 0,
        prefix_cache::GetOutcome::Miss => 1,
        prefix_cache::GetOutcome::Refused => 2,
    }
}

/// Copy the cache counters into `out`. Returns 0, or 1 for a null argument.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_stats(
    c: *mut prefix_cache::PrefixCache,
    out: *mut prefix_cache::RbPrefixStats,
) -> i32 {
    if c.is_null() || out.is_null() {
        return 1;
    }
    let cache = unsafe { &*c };
    unsafe { *out = cache.stats() };
    0
}

/// Drop one tenant's entries in memory and its directory on disk. Returns the
/// number of in-memory entries removed; other tenants are untouched even when
/// their page content is identical.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_purge(
    c: *mut prefix_cache::PrefixCache,
    org: *const c_char,
    owner: *const c_char,
    scope: *const c_char,
) -> u64 {
    if c.is_null() {
        return 0;
    }
    let tenant =
        prefix_cache::TenantTag::of(&cstr_string(org), &cstr_string(owner), &cstr_string(scope));
    unsafe { &*c }.purge_tenant(tenant)
}
