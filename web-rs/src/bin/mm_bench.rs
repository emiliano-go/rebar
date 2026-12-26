use candle_core::{DType, Device, Tensor};
use std::time::Instant;
fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu;
    for &dt in &[DType::F32, DType::F16] {
        let a = Tensor::randn(0f32, 1.0, (175, 384), &dev)?.to_dtype(dt)?;
        let w = Tensor::randn(0f32, 1.0, (384, 384), &dev)?.to_dtype(dt)?;
        let w2 = Tensor::randn(0f32, 1.0, (384, 1536), &dev)?.to_dtype(dt)?;
        let t = Instant::now();
        for _ in 0..20 { let _ = a.matmul(&w)?; }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / 20.0;
        let flops = 2.0 * 175.0 * 384.0 * 384.0;
        println!("{:?} [175,384]x[384,384]: {:.3} ms, {:.1} GFLOPS", dt, ms, flops / (ms * 1e6));
        let t = Instant::now();
        for _ in 0..20 { let _ = a.matmul(&w2)?; }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / 20.0;
        let flops = 2.0 * 175.0 * 384.0 * 1536.0;
        println!("{:?} [175,384]x[384,1536]: {:.3} ms, {:.1} GFLOPS", dt, ms, flops / (ms * 1e6));
    }
    Ok(())
}
