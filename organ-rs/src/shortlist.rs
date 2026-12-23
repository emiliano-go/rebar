//! Registry-bounded shortlist scoring: the hot loop behind
//! `core_py.schema_surface.bounded_shortlist`.
//!
//! The caller tokenises the request and every offered tool once and hands
//! over token ids (u32), grouped per tool into six evidence fields
//! (name/aliases, description, parameter names, parameter descriptions,
//! enum values, examples) plus the tool's canonical name split into coverage
//! tokens and the full phrase. This kernel computes, per field, an IDF over
//! the offered catalogue (the turn's domain context) and a specificity
//! scale from the average field length, then one score per tool:
//!
//! `sum_field w_field * sum_{shared token} idf_field(token)
//!  + 0.6 * name_coverage + 0.8 * phrase_present`
//!
//! Everything is derived from the offered specs; no tool name is known here.
//! The Python rule is the parity-tested fallback when the library is absent.

use std::collections::HashMap;

/// Evidence fields per tool: name, desc, params, pdesc, enum, examples.
pub const FIELDS: usize = 6;

const FIELD_WEIGHTS: [f32; FIELDS] = [1.0, 0.35, 0.8, 0.5, 0.4, 0.5];
const NAME_COVERAGE: f32 = 0.6;
const PHRASE_BONUS: f32 = 0.8;
const IDF_EXPONENT: f32 = 0.5;

unsafe fn as_slice<'a>(ptr: *const u32, len: usize) -> &'a [u32] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn contains_phrase(haystack: &[u32], phrase: &[u32]) -> bool {
    if phrase.is_empty() || phrase.len() > haystack.len() {
        return false;
    }
    haystack.windows(phrase.len()).any(|w| w == phrase)
}

/// Score one catalogue.
///
/// Inputs are flat arrays prepared by the caller:
/// * `q_ids`: query token ids (duplicates allowed).
/// * `field_tokens` + `field_off`: per tool, `FIELDS` consecutive fields;
///   `field_off` has `n_tools * FIELDS + 1` entries and each field is a
///   duplicate-free token list.
/// * `cover_tokens` + `cover_off`: per tool, canonical-name tokens of at
///   least three characters (`n_tools + 1` offsets).
/// * `phrase_tokens` + `phrase_off`: per tool, the canonical name in order
///   (`n_tools + 1` offsets), used for the contiguous phrase bonus.
///
/// Writes one score (and the shared-token count) per tool. Returns 0 on
/// success, -1 on a malformed layout.
#[no_mangle]
pub unsafe extern "C" fn rb_shortlist_score(
    n_tools: usize,
    q_ids: *const u32,
    n_q: usize,
    field_tokens: *const u32,
    n_field_tokens: usize,
    field_off: *const u32,
    n_field_off: usize,
    cover_tokens: *const u32,
    n_cover: usize,
    cover_off: *const u32,
    n_cover_off: usize,
    phrase_tokens: *const u32,
    n_phrase: usize,
    phrase_off: *const u32,
    n_phrase_off: usize,
    out_scores: *mut f32,
    out_hits: *mut u32,
) -> i32 {
    if n_tools == 0 {
        return 0;
    }
    if out_scores.is_null()
        || n_field_off != n_tools * FIELDS + 1
        || n_cover_off != n_tools + 1
        || n_phrase_off != n_tools + 1
    {
        return -1;
    }
    let q = as_slice(q_ids, n_q);
    let fields = as_slice(field_tokens, n_field_tokens);
    let foff = as_slice(field_off, n_field_off);
    let cover = as_slice(cover_tokens, n_cover);
    let coff = as_slice(cover_off, n_cover_off);
    let phrase = as_slice(phrase_tokens, n_phrase);
    let poff = as_slice(phrase_off, n_phrase_off);
    let qset: std::collections::HashSet<u32> = q.iter().copied().collect();

    // Per-field IDF over the offered catalogue, scaled by field specificity.
    let mut idf: Vec<HashMap<u32, f32>> = Vec::with_capacity(FIELDS);
    for f in 0..FIELDS {
        let mut df: HashMap<u32, u32> = HashMap::new();
        let mut total = 0usize;
        for i in 0..n_tools {
            let a = foff[i * FIELDS + f] as usize;
            let b = foff[i * FIELDS + f + 1] as usize;
            if a > b || b > fields.len() {
                return -1;
            }
            for &t in &fields[a..b] {
                *df.entry(t).or_insert(0) += 1;
                total += 1;
            }
        }
        let n = n_tools as f32;
        let avg = total as f32 / n;
        let scale = if avg > 0.0 { 1.0 / avg.sqrt() } else { 1.0 };
        let mut map = HashMap::with_capacity(df.len());
        for (t, c) in df {
            let c = c as f32;
            let value = (1.0 + (n - c + 0.5) / (c + 0.5)).ln().powf(IDF_EXPONENT)
                * scale;
            map.insert(t, value);
        }
        idf.push(map);
    }

    for i in 0..n_tools {
        let mut score = 0f32;
        let mut hits = 0u32;
        for f in 0..FIELDS {
            let a = foff[i * FIELDS + f] as usize;
            let b = foff[i * FIELDS + f + 1] as usize;
            let weight = FIELD_WEIGHTS[f];
            for &t in &fields[a..b] {
                if qset.contains(&t) {
                    score += weight * idf[f].get(&t).copied().unwrap_or(0.0);
                    hits += 1;
                }
            }
        }
        let ca = coff[i] as usize;
        let cb = coff[i + 1] as usize;
        if cb > ca {
            if cb > cover.len() {
                return -1;
            }
            let hit = cover[ca..cb].iter().filter(|t| qset.contains(t)).count();
            score += NAME_COVERAGE * hit as f32 / (cb - ca) as f32;
        }
        let pa = poff[i] as usize;
        let pb = poff[i + 1] as usize;
        if pb > pa {
            if pb > phrase.len() {
                return -1;
            }
            if contains_phrase(q, &phrase[pa..pb]) {
                score += PHRASE_BONUS;
            }
        }
        unsafe {
            *out_scores.add(i) = score;
            if !out_hits.is_null() {
                *out_hits.add(i) = hits;
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(n: usize, q: &[u32], fields: &[Vec<u32>], cover: &[Vec<u32>],
             phrase: &[Vec<u32>]) -> (Vec<f32>, Vec<u32>) {
        // fields is n * FIELDS
        let mut ft = Vec::new();
        let mut fo = vec![0u32];
        for f in fields {
            ft.extend_from_slice(f);
            fo.push(ft.len() as u32);
        }
        let mut ct = Vec::new();
        let mut co = vec![0u32];
        for c in cover {
            ct.extend_from_slice(c);
            co.push(ct.len() as u32);
        }
        let mut pt = Vec::new();
        let mut po = vec![0u32];
        for p in phrase {
            pt.extend_from_slice(p);
            po.push(pt.len() as u32);
        }
        let mut out = vec![0f32; n];
        let mut hits = vec![0u32; n];
        let rc = unsafe {
            rb_shortlist_score(n, q.as_ptr(), q.len(), ft.as_ptr(), ft.len(),
                                fo.as_ptr(), fo.len(), ct.as_ptr(), ct.len(),
                                co.as_ptr(), co.len(), pt.as_ptr(), pt.len(),
                                po.as_ptr(), po.len(), out.as_mut_ptr(),
                                hits.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        (out, hits)
    }

    #[test]
    fn matching_name_outranks_unrelated() {
        let fields = vec![vec![1, 2], vec![], vec![], vec![], vec![], vec![],
                         vec![3], vec![], vec![], vec![], vec![], vec![]];
        let cover = vec![vec![1], vec![3]];
        let phrase = vec![vec![1], vec![3]];
        let (s, _) = score(2, &[1], &fields, &cover, &phrase);
        assert!(s[0] > s[1]);
        assert!(s[1] >= 0.0);
    }

    #[test]
    fn phrase_bonus_needs_contiguity() {
        let fields = vec![vec![1, 2], vec![], vec![], vec![], vec![], vec![]];
        let cover = vec![vec![1, 2]];
        let phrase = vec![vec![1, 2]];
        let (joined, _) = score(1, &[1, 2], &fields, &cover, &phrase);
        let (split, _) = score(1, &[1, 9, 2], &fields, &cover, &phrase);
        assert!(joined[0] > split[0]);
    }

    #[test]
    fn common_token_weighs_less_than_unique() {
        // token 1 appears in both tools, token 2 only in the first
        let fields = vec![vec![1, 2], vec![], vec![], vec![], vec![], vec![],
                         vec![1], vec![], vec![], vec![], vec![], vec![]];
        let cover = vec![vec![], vec![]];
        let phrase = vec![vec![], vec![]];
        let (s, _) = score(2, &[1, 2], &fields, &cover, &phrase);
        let (only_common, _) = score(2, &[1], &fields, &cover, &phrase);
        assert!(s[0] - only_common[0] > only_common[0] - s[1]);
    }

    #[test]
    fn malformed_layout_is_refused() {
        let mut out = vec![0f32; 2];
        let q = [1u32];
        let rc = unsafe {
            rb_shortlist_score(2, q.as_ptr(), 1, std::ptr::null(), 0,
                                std::ptr::null(), 3, std::ptr::null(), 0,
                                std::ptr::null(), 2, std::ptr::null(), 0,
                                std::ptr::null(), 2, out.as_mut_ptr(),
                                std::ptr::null_mut())
        };
        assert_eq!(rc, -1);
    }
}
