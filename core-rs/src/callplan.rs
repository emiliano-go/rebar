//! Call-planning text primitives.
//!
//! `numeric_occurrences` in `core_py/call_plan.py` scans a request for
//! figures before pairing stated values across calls.  The scan is the only
//! loop over the text in that path; everything else is dictionary work over
//! a handful of decoded calls.  This module is the same scan in Rust: one
//! pass over the codepoints, the identical number grammar (currency mark,
//! sign, grouped thousands, decimal point, percent suffix) and the identical
//! comma-ambiguity rule ("5,10" is a list when a separator follows it, a
//! decimal otherwise).
//!
//! Input is codepoints (u32), like the other fastpath kernels.  Output is a
//! flat buffer of four u64 per occurrence: start, end, the f64 bits of the
//! value, and the percent flag.  The caller frees it with `rb_free_u64`.

const DOLLAR: u32 = b'$' as u32;
const EURO: u32 = 0x20AC;
const POUND: u32 = 0xA3;

fn is_word(c: u32) -> bool {
    c < 128 && ((c as u8).is_ascii_alphanumeric() || c == b'_' as u32)
}

fn is_digit(c: u32) -> bool {
    c < 128 && (c as u8).is_ascii_digit()
}

fn is_space(c: u32) -> bool {
    c < 128 && (c as u8).is_ascii_whitespace()
}

/// The value of one numeric literal: grouped thousands read as one number,
/// any other comma as a decimal point (the Python `_number_value`).
fn number_value(raw: &[u32]) -> Option<f64> {
    let text: String = raw.iter().map(|&c| c as u8 as char).collect();
    let body = text.strip_prefix('-').unwrap_or(&text);
    let mut parts = body.split(',');
    let first = parts.next().unwrap_or("");
    let rest: Vec<&str> = parts.collect();
    let grouped = !rest.is_empty()
        && (1..=3).contains(&first.len())
        && first.chars().all(|c| c.is_ascii_digit())
        && rest.iter().enumerate().all(|(i, part)| {
            let (digits, dec) = match part.split_once('.') {
                Some((d, f)) => (d, Some(f)),
                None => (*part, None),
            };
            let last = i + 1 == rest.len();
            digits.len() == 3
                && digits.chars().all(|c| c.is_ascii_digit())
                && match dec {
                    None => true,
                    Some(f) => {
                        last && !f.is_empty()
                            && f.chars().all(|c| c.is_ascii_digit())
                    }
                }
        });
    let normalised = if grouped {
        text.replace(',', "")
    } else {
        text.replace(',', ".")
    };
    normalised.parse::<f64>().ok()
}

/// `\s*(?:,|;|and\b|or\b|&)` at `i`: the separator that makes "5,10" a list.
fn comma_starts_list(text: &[u32], mut i: usize) -> bool {
    while i < text.len() && is_space(text[i]) {
        i += 1;
    }
    if i >= text.len() {
        return false;
    }
    match text[i] {
        c if c == b',' as u32 || c == b';' as u32 || c == b'&' as u32 => true,
        _ => {
            let word: String = text[i..].iter().take(3)
                .map(|&c| c as u8 as char).collect();
            let low = word.to_ascii_lowercase();
            (low.starts_with("and")
                && !text.get(i + 3).map(|&c| is_word(c)).unwrap_or(false))
                || (low.starts_with("or")
                    && !text.get(i + 2).map(|&c| is_word(c)).unwrap_or(false))
        }
    }
}

/// One scan: `(start, end, value, percent)` for every figure in `text`.
pub fn numeric_spans(text: &[u32]) -> Vec<(usize, usize, f64, u32)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let boundary = i == 0
            || (!is_word(text[i - 1]) && text[i - 1] != b'.' as u32);
        if !boundary {
            i += 1;
            continue;
        }
        let mut j = i;
        if j < text.len() && matches!(text[j], DOLLAR | EURO | POUND) {
            j += 1;
            while j < text.len() && is_space(text[j]) {
                j += 1;
            }
        }
        let start = j;
        if j < text.len() && text[j] == b'-' as u32 {
            j += 1;
        }
        if j >= text.len() || !is_digit(text[j]) {
            i += 1;
            continue;
        }
        let mut saw_dot = false;
        while j < text.len() {
            let c = text[j];
            if is_digit(c) || (c == b',' as u32 && !saw_dot) {
                j += 1;
            } else if c == b'.' as u32 && !saw_dot
                && text.get(j + 1).map(|&n| is_digit(n)).unwrap_or(false)
            {
                saw_dot = true;
                j += 1;
            } else {
                break;
            }
        }
        let raw = &text[start..j];
        let value = match number_value(raw) {
            Some(v) => v,
            None => {
                i = j;
                continue;
            }
        };
        let mut k = j;
        while k < text.len() && is_space(text[k]) {
            k += 1;
        }
        let percent = u32::from(k < text.len() && text[k] == b'%' as u32);
        let raw_text: String = raw.iter().map(|&c| c as u8 as char).collect();
        let ambiguous = {
            let mut parts = raw_text.split(',');
            let first = parts.next().unwrap_or("").trim_start_matches('-');
            let second = parts.next().unwrap_or("");
            parts.next().is_none()
                && !first.is_empty()
                && first.len() <= 3
                && first.chars().all(|c| c.is_ascii_digit())
                && (1..=2).contains(&second.len())
                && second.chars().all(|c| c.is_ascii_digit())
        };
        if ambiguous && comma_starts_list(text, j) {
            let (whole, frac) = raw_text.split_once(',').unwrap();
            out.push((start, start + whole.len(), whole.parse().unwrap_or(0.0), 0));
            let base = start + whole.len() + 1;
            out.push((base, base + frac.len(), frac.parse().unwrap_or(0.0), 0));
        } else {
            out.push((start, j, value, percent));
        }
        i = j.max(i + 1);
    }
    out
}

fn write_out(items: &[(usize, usize, f64, u32)], out_ptr: *mut *mut u64,
             out_len: *mut usize) -> i32 {
    let mut buf: Vec<u64> = Vec::with_capacity(items.len() * 4);
    for &(s, e, v, p) in items {
        buf.push(s as u64);
        buf.push(e as u64);
        buf.push(v.to_bits());
        buf.push(p as u64);
    }
    let boxed = buf.into_boxed_slice();
    let len = boxed.len();
    unsafe {
        *out_len = len;
        *out_ptr = Box::into_raw(boxed) as *mut u64;
    }
    0
}

/// Fastpath entry: numeric occurrences of `text` as quadruples.
#[no_mangle]
pub unsafe extern "C" fn rb_numeric_spans(
    text: *const u32,
    text_len: usize,
    out_ptr: *mut *mut u64,
    out_len: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() || (text.is_null() && text_len > 0) {
        return -1;
    }
    let text = if text_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(text, text_len) }
    };
    let items = numeric_spans(text);
    write_out(&items, out_ptr, out_len)
}

/// Fastpath entry for a UTF-8 request: the same scan, with the caller
/// passing bytes (encoding is a C-level copy) instead of marshalling
/// codepoints one by one.  Returned offsets are codepoint indices, the
/// unit the Python string uses.
#[no_mangle]
pub unsafe extern "C" fn rb_numeric_spans_utf8(
    text: *const u8,
    text_len: usize,
    out_ptr: *mut *mut u64,
    out_len: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() || (text.is_null() && text_len > 0) {
        return -1;
    }
    let bytes = if text_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(text, text_len) }
    };
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(_) => return -2,
    };
    let cps: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let items = numeric_spans(&cps);
    write_out(&items, out_ptr, out_len)
}

/// Free a buffer returned by this module.
#[no_mangle]
pub unsafe extern "C" fn rb_free_u64(ptr: *mut u64, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(s: &str) -> Vec<(usize, usize, f64, u32)> {
        let cps: Vec<u32> = s.chars().map(|c| c as u32).collect();
        numeric_spans(&cps)
    }

    #[test]
    fn plain_numbers() {
        let got = spans("length 5 and area 0.01");
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].0, got[0].2), (7, 5.0));
        assert_eq!((got[1].0, got[1].2), (18, 0.01));
    }

    #[test]
    fn comma_list_is_several_items() {
        let got = spans("factorial of 5,10 and 15");
        let vals: Vec<f64> = got.iter().map(|x| x.2).collect();
        assert_eq!(vals, vec![5.0, 10.0, 15.0]);
    }

    #[test]
    fn comma_decimal_stays_one() {
        let got = spans("a mass of 1,5 kg");
        assert_eq!(got.len(), 1);
        assert!((got[0].2 - 1.5).abs() < 1e-9);
    }

    #[test]
    fn grouped_thousands() {
        let got = spans("$1,000 and $2,500");
        let vals: Vec<f64> = got.iter().map(|x| x.2).collect();
        assert_eq!(vals, vec![1000.0, 2500.0]);
    }

    #[test]
    fn percent_flag_and_end() {
        let got = spans("95% confidence");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].3, 1);
        assert_eq!(got[0].1, 2);
    }

    #[test]
    fn one_decimal() {
        assert_eq!(spans("0.7").len(), 1);
        assert_eq!(spans("of 0.7").len(), 1);
    }

    #[test]
    fn several_decimals() {
        let got = spans("values 0.7, 0.8, and 0.9");
        let vals: Vec<f64> = got.iter().map(|x| x.2).collect();
        assert_eq!(vals, vec![0.7, 0.8, 0.9]);
    }

    #[test]
    fn utf8_entry_matches_the_codepoint_scan() {
        let text = "pay 5,10 and 15\u{20ac} for \u{3bb} = 0.7";
        let cps: Vec<u32> = text.chars().map(|c| c as u32).collect();
        let want = numeric_spans(&cps);
        let mut out: *mut u64 = std::ptr::null_mut();
        let mut len: usize = 0;
        let rc = unsafe {
            rb_numeric_spans_utf8(text.as_ptr(), text.len(), &mut out, &mut len)
        };
        assert_eq!(rc, 0);
        let got: Vec<u64> = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { rb_free_u64(out, len) };
        let flat: Vec<u64> = want.iter().flat_map(|&(s, e, v, p)| {
            vec![s as u64, e as u64, v.to_bits(), p as u64]
        }).collect();
        assert_eq!(got, flat);
    }

    #[test]
    fn a_digit_inside_a_word_is_not_a_figure() {
        assert_eq!(spans("model3 and h1").len(), 0);
    }
}
