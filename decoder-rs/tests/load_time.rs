//! Loading a dump is a fixed cost, not a function of the context window.
//!
//! The KV rings are allocated for the whole window, so clearing them at load
//! touches hundreds of megabytes that a decode would otherwise fault in only
//! as it uses them. That was the difference between a load in milliseconds
//! and one near a second; this test pins the millisecond side.
//!
//! There is no production dump in the repository, so the test measures one
//! the caller names:
//!
//!     REBAR_LOAD_DUMP=/path/to/model.pt.rs.bin cargo test --test load_time
//!
//! Without it there is nothing large enough to time and the test returns.

use rebar_decoder::model::Decoder;
use std::time::{Duration, Instant};

/// This machine on 2026-12-17 (s2r32k-ptraux, 8 layers, window 32768), as
/// the best of five loads: 9.8 ms release and 19.3 ms debug after the fix,
/// against 125 ms release and 244 ms debug before it. Three times the
/// measured cost, rounded up. Debug gets its own, larger budget because the
/// unoptimised loader is an order of magnitude slower, and one shared limit
/// would be either flaky or toothless.
fn limit() -> Duration {
    if cfg!(debug_assertions) {
        Duration::from_millis(75)
    } else {
        Duration::from_millis(25)
    }
}

#[test]
fn load_is_milliseconds_not_a_second() {
    let Some(path) = std::env::var_os("REBAR_LOAD_DUMP") else {
        eprintln!("skipped: set REBAR_LOAD_DUMP to a decoder dump to measure the load");
        return;
    };
    let path = path.to_string_lossy().to_string();

    let mut times = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        let d = Decoder::load(&path).expect("load the dump");
        times.push(t.elapsed());
        drop(d);
    }
    // The best of five, not the median: a load can be delayed by contention
    // or by the allocator reusing a dropped decoder's arena, and neither is
    // the cost this measures. A faster run than the truth is impossible, so
    // the minimum is the honest estimator and a median here would flake.
    times.sort();
    let best = times[0];
    eprintln!("load best {best:?} of {times:?}");
    assert!(
        best < limit(),
        "load best {best:?} is over the {:?} budget: a load must not \
         touch the whole KV window",
        limit()
    );
}
