//! Epilogue cost: f32 scale+offset vs integer shift, per accumulator element.
use std::time::Instant;
fn main() {
    let n = 1usize << 16;
    let acc: Vec<i32> = (0..n).map(|i| (i as i32) * 37 - 1000).collect();
    let scale = 0.0123f32; let zp = 1234i32; let reps = 200usize;
    let mut sink = 0f32;
    let t = Instant::now();
    for _ in 0..reps { for &a in &acc { sink += (a as f32) * scale - zp as f32; } }
    let a_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let t = Instant::now();
    for _ in 0..reps { for &a in &acc { sink += ((a - zp) >> 8) as f32; } }
    let b_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
    println!("{{\"f32_epilogue_ms\":{:.5},\"shift_epilogue_ms\":{:.5},\"ratio\":{:.2},\"sink\":{}}}", a_ms, b_ms, a_ms / b_ms, sink);
}
