use super::*;

/// A deterministic byte stream, never EOT, so the stream is not special.
fn stream(n: usize, seed: usize) -> Vec<u16> {
    (0..n).map(|i| ((seed + i * 7) % 250 + 1) as u16).collect()
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Compare a batch's logits row against the serialized path's row for the
/// same session and position: the largest absolute logit difference and
/// whether the proposed byte agrees.
fn diff(a: &[f32], b: &[f32]) -> (f32, bool) {
    assert_eq!(a.len(), b.len());
    let mut m = 0f32;
    for (x, y) in a.iter().zip(b) {
        m = m.max((x - y).abs());
    }
    (m, argmax(a) == argmax(b))
}

/// Run one session serially in `dec`, returning one logits row per token.
fn serial(dec: &mut Decoder, st: &mut State, toks: &[u16]) -> Vec<Vec<f32>> {
    std::mem::swap(&mut dec.st, st);
    dec.reset();
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let pos = dec.st.t;
        let room =
            (dec.cfg.band - pos % dec.cfg.band).min(dec.cfg.tile - pos % dec.cfg.tile);
        let j = (i + room).min(toks.len());
        let mut rows = vec![0f32; (j - i) * VOCAB];
        dec.step_into(&toks[i..j], true, &mut rows);
        for r in 0..j - i {
            out.push(rows[r * VOCAB..(r + 1) * VOCAB].to_vec());
        }
        i = j;
    }
    std::mem::swap(&mut dec.st, st);
    out
}

#[test]
fn batched_decode_rows_match_serial_sessions() {
    eprintln!("dump: {:?}", shipped_dump());
    let Some(path) = shipped_dump() else { return };
    let mut ser = Decoder::load(path).unwrap();
    let mut bat = Decoder::load(path).unwrap();
    if !bat.can_batch() {
        return;
    }
    let cfg = bat.cfg;
    let p1 = stream(150, 3);
    let p2 = stream(70, 11);

    let mut s1 = State::fresh(&cfg);
    let mut s2 = State::fresh(&cfg);
    let r1 = serial(&mut ser, &mut s1, &p1);
    let r2 = serial(&mut ser, &mut s2, &p2);

    let mut sess = vec![State::fresh(&cfg), State::fresh(&cfg)];
    let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
    for k in 0..p1.len().max(p2.len()) {
        let mut rows = Vec::new();
        if k < p1.len() {
            rows.push((0u32, p1[k]));
        }
        if k < p2.len() {
            rows.push((1u32, p2[k]));
        }
        let out = bat.step_rows(&mut sess, &rows);
        for (r, &(s, _)) in rows.iter().enumerate() {
            got[s as usize].push(out[r * VOCAB..(r + 1) * VOCAB].to_vec());
        }
    }
    let mut worst = 0f32;
    let mut flips = 0;
    for k in 0..p1.len() {
        let (m, same) = diff(&r1[k], &got[0][k]);
        worst = worst.max(m);
        flips += usize::from(!same);
    }
    for k in 0..p2.len() {
        let (m, same) = diff(&r2[k], &got[1][k]);
        worst = worst.max(m);
        flips += usize::from(!same);
    }
    eprintln!("decode rows: max |logit diff| {worst:e}, argmax flips {flips}");
    assert_eq!(flips, 0, "batched rows proposed a different byte");
    assert!(worst < 1e-3, "batched rows drifted: {worst}");
}

#[test]
fn batched_prefill_runs_match_serial_chunks() {
    let Some(path) = shipped_dump() else { return };
    let mut ser = Decoder::load(path).unwrap();
    let mut bat = Decoder::load(path).unwrap();
    if !bat.can_batch() {
        return;
    }
    let cfg = bat.cfg;
    let p1 = stream(140, 5);
    let p2 = stream(90, 17);
    let mut s1 = State::fresh(&cfg);
    let mut s2 = State::fresh(&cfg);
    let r1 = serial(&mut ser, &mut s1, &p1);
    let r2 = serial(&mut ser, &mut s2, &p2);

    // One mixed step per band: session 0 fills most of it, session 1 one row.
    let mut sess = vec![State::fresh(&cfg), State::fresh(&cfg)];
    let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
    let (mut i1, mut i2) = (0usize, 0usize);
    while i1 < p1.len() || i2 < p2.len() {
        let t1 = sess[0].t;
        let room1 = if i1 < p1.len() {
            (cfg.band - t1 % cfg.band).min(cfg.tile - t1 % cfg.tile)
        } else {
            0
        };
        let take1 = room1.min(p1.len() - i1).min(cfg.band - 1);
        let take2 = usize::from(i2 < p2.len());
        let mut rows = Vec::new();
        for k in 0..take1 {
            rows.push((0u32, p1[i1 + k]));
        }
        if take2 == 1 {
            rows.push((1u32, p2[i2]));
        }
        if rows.is_empty() {
            break;
        }
        let out = bat.step_rows(&mut sess, &rows);
        for (r, &(s, _)) in rows.iter().enumerate() {
            got[s as usize].push(out[r * VOCAB..(r + 1) * VOCAB].to_vec());
        }
        i1 += take1;
        i2 += take2;
    }
    let mut worst = 0f32;
    let mut flips = 0;
    for k in 0..p1.len() {
        let (m, same) = diff(&r1[k], &got[0][k]);
        worst = worst.max(m);
        flips += usize::from(!same);
    }
    for k in 0..p2.len() {
        let (m, same) = diff(&r2[k], &got[1][k]);
        worst = worst.max(m);
        flips += usize::from(!same);
    }
    eprintln!("prefill rows: max |logit diff| {worst:e}, argmax flips {flips}");
    assert_eq!(flips, 0, "batched prefill proposed a different byte");
    assert!(worst < 1e-3, "batched prefill drifted: {worst}");
}

#[test]
fn an_empty_queue_does_no_work() {
    let Some(path) = shipped_dump() else { return };
    let dec = Decoder::load(path).unwrap();
    let mut sd = crate::model::serving_sched::ServingDecoder::new(
        dec,
        crate::model::serving_sched::ServeCfg::new(64),
    );
    for _ in 0..10 {
        assert!(sd.step().is_empty());
    }
    assert_eq!(sd.stats.steps, 0, "an idle loop counted a step");
    assert_eq!(sd.sessions.len(), 0, "an idle loop opened a session");
}

#[test]
fn interactive_admission_stops_at_its_cap() {
    let Some(path) = shipped_dump() else { return };
    let dec = Decoder::load(path).unwrap();
    let mut cfg = crate::model::serving_sched::ServeCfg::new(64);
    cfg.cap_interactive = 25;
    let mut sd = crate::model::serving_sched::ServingDecoder::new(dec, cfg);
    for i in 0..40 {
        sd.open(vec![(i % 90 + 1) as u16; 8], 4, true);
    }
    let _ = sd.step();
    assert_eq!(sd.in_flight(), 25, "interactive admission went past its cap");
    assert_eq!(sd.waiting(), 15);
    assert_eq!(sd.stats.max_int_sessions, 25);
}
