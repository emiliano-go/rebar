//! Serving invariants of the general injection, through the public ABI only:
//! concurrent sessions cannot see each other's deltas, a multi-row call is the
//! same as the row-by-row walk, and a prefix-cache entry is refused across
//! injectors. Every test skips (not fails) when the shipped dump is absent,
//! like the decoder's other dump-dependent tests.

use rebar_decoder::model::Decoder;
use rebar_decoder::prefix_cache::{GetOutcome, PrefixCache, PutError, DEFAULT_PAGE_SIZE};
use rebar_decoder::*;

const TARGET_OUT: u32 = 1;

fn dump() -> Option<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    std::path::Path::new(path)
        .exists()
        .then(|| path.to_string())
}

fn open(path: &str) -> Decoder {
    Decoder::load(path).expect("load the shipped dump")
}

/// Activate every capability the handle reports, including the injection bit
/// (it is not in the default mask because it can change the baseline).
fn activate(d: &mut Decoder) {
    let mask = d.features();
    d.set_features(mask);
}

fn bias(width: usize, seed: f32) -> Vec<f32> {
    (0..width)
        .map(|i| (i as f32 + 1.0) * 0.001 * seed)
        .collect()
}

fn install(d: &mut Decoder, payload: &[f32]) {
    let d_width = d.cfg.d;
    let module = rebar_decoder::injection::ModuleInjection::new(
        rebar_decoder::injection::InjectKind::Bias,
        1.0,
        payload,
        1,
        1,
        d_width,
        d_width,
        d_width,
    )
    .expect("valid bias");
    d.injection
        .set(
            d.cfg.layers,
            0,
            rebar_decoder::injection::InjectTarget::Out,
            module,
        )
        .expect("install");
}

fn step(d: &mut Decoder, tokens: &[u16]) -> Vec<f32> {
    d.reset();
    d.step(tokens)
}

/// Two sessions with different payloads, run concurrently and then one at a
/// time, must produce exactly the sequential logits: a handle owns its delta
/// and nothing is shared through the loaded weights.
#[test]
fn concurrent_sessions_are_isolated() {
    let Some(path) = dump() else { return };
    let prompt = [256u16, b'h' as u16, b'i' as u16];

    let run = |payload: f32| {
        let mut d = open(&path);
        activate(&mut d);
        let width = d.cfg.d;
        install(&mut d, &bias(width, payload));
        (step(&mut d, &prompt), d.injection_identity())
    };
    // Sequential ground truth for each payload.
    let (seq_a, dig_a) = run(1.0);
    let (seq_b, dig_b) = run(-2.0);
    assert_ne!(seq_a, seq_b, "different payloads must differ");
    assert_ne!(dig_a, 0);
    assert_ne!(dig_a, dig_b);

    let p1 = path.clone();
    let p2 = path.clone();
    let t1 = std::thread::spawn(move || {
        let mut d = open(&p1);
        activate(&mut d);
        let width = d.cfg.d;
        install(&mut d, &bias(width, 1.0));
        (step(&mut d, &prompt), d.injection_identity())
    });
    let t2 = std::thread::spawn(move || {
        let mut d = open(&p2);
        activate(&mut d);
        let width = d.cfg.d;
        install(&mut d, &bias(width, -2.0));
        (step(&mut d, &prompt), d.injection_identity())
    });
    let (con_a, cdig_a) = t1.join().unwrap();
    let (con_b, cdig_b) = t2.join().unwrap();
    assert_eq!(con_a, seq_a, "session A saw another session's delta");
    assert_eq!(con_b, seq_b, "session B saw another session's delta");
    assert_eq!((cdig_a, cdig_b), (dig_a, dig_b));
}

/// A call over several rows carries no state between them. The batched GEMM
/// and the incremental walk already differ by float reassociation (measured
/// on this dump: ~0.018 on the largest logit), so the bound is that noise
/// plus a margin; cross-row leakage of a delta would be far larger. The exact
/// row-independence of every delta kind is asserted in the module's unit
/// tests, where the arithmetic is the only thing under test.
#[test]
fn batch_rows_are_isolated() {
    let Some(path) = dump() else { return };
    let tokens = [256u16, b'o' as u16, b'k' as u16];
    let worst_diff = |d: &mut Decoder| {
        let batched = step(d, &tokens);
        d.reset();
        let mut walked = Vec::new();
        for t in tokens {
            walked = d.step(&[t]);
        }
        batched
            .iter()
            .zip(&walked)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    };

    let mut base = open(&path);
    activate(&mut base);
    let base_worst = worst_diff(&mut base);

    let mut injected = open(&path);
    activate(&mut injected);
    let width = injected.cfg.d;
    install(&mut injected, &bias(width, 1.0));
    let inj_worst = worst_diff(&mut injected);
    assert!(
        inj_worst <= base_worst + 0.01,
        "injection added {:.4} of row cross-talk over the {:.4} baseline noise",
        (inj_worst - base_worst).max(0.0),
        base_worst
    );
}
/// A prefix entry written under one injector is refused for a handle with a
/// different one (or none), and served to a handle with the same one.
#[test]
fn prefix_cache_refuses_cross_injector() {
    let Some(path) = dump() else { return };
    let cache = PrefixCache::open(None, "inject-test", 64 << 20, 0, DEFAULT_PAGE_SIZE)
        .expect("memory cache");
    let tenant = rebar_decoder::prefix_cache::TenantTag::of("org", "owner", "scope");
    let tokens = [256u16, b'p' as u16, b'q' as u16];

    let mut a = open(&path);
    activate(&mut a);
    let width = a.cfg.d;
    install(&mut a, &bias(width, 1.0));
    a.step(&tokens);
    cache
        .put(&a, tenant, &tokens)
        .expect("put under injector A");

    let mut same = open(&path);
    activate(&mut same);
    let width = same.cfg.d;
    install(&mut same, &bias(width, 1.0));
    assert_eq!(cache.get(&mut same, tenant, &tokens), GetOutcome::Hit);

    let mut other = open(&path);
    activate(&mut other);
    let width = other.cfg.d;
    install(&mut other, &bias(width, 3.0));
    assert_eq!(
        cache.get(&mut other, tenant, &tokens),
        GetOutcome::Refused,
        "KV from injector A must not be served to injector B"
    );

    let mut baseline = open(&path);
    activate(&mut baseline);
    assert_eq!(
        cache.get(&mut baseline, tenant, &tokens),
        GetOutcome::Refused,
        "KV computed under an injector must not be served to the baseline"
    );

    // A handle that has not decoded the prefix is refused for a different
    // reason (position), which is the existing contract, not this one.
    let mut fresh = open(&path);
    activate(&mut fresh);
    let width = fresh.cfg.d;
    install(&mut fresh, &bias(width, 1.0));
    assert_eq!(cache.get(&mut fresh, tenant, &tokens), GetOutcome::Hit);
    assert_eq!(
        cache.put(&fresh, tenant, &tokens[..1]),
        Err(PutError::PositionMismatch)
    );
}
