use std::sync::mpsc;
use std::time::Instant;
fn main() {
    let (tx, rx) = mpsc::sync_channel::<(u32, mpsc::Sender<()>)>(64);
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        while let Ok((v, d)) = rx.recv() {
            std::hint::black_box(v);
            let _ = d.send(());
        }
    });
    let n = 5000;
    let t0 = Instant::now();
    for i in 0..n {
        let _ = tx.send((i, done_tx.clone()));
        let _ = done_rx.recv();
    }
    let dt = t0.elapsed().as_secs_f64() / n as f64;
    println!("one job round trip: {:.2} us", dt * 1e6);
    drop(tx);
    let _ = h.join();
}
