//! Numerical / parity checks for the hand-written backprop and losses.

use jepa_proto::data::load_jsonl;
use jepa_proto::experiment::{run, Arm, Dataset};
use jepa_proto::model::*;
use jepa_proto::optim::ema_update;
use jepa_proto::probe::*;
use jepa_proto::rng::Rng;

fn tiny_cfg() -> Config {
    Config {
        d: 4,
        f: 6,
        blocks: 1,
        len_text: 5,
        len_target: 4,
    }
}

fn tiny_inputs() -> (Vec<u16>, Vec<usize>, usize, usize) {
    let b = 2;
    let l = 5;
    let mut ids = vec![0u16; b * l];
    for i in 0..b * l {
        ids[i] = ((i * 37 + 11) % 251) as u16;
    }
    (ids, vec![5, 3], b, l)
}

#[test]
fn encoder_gradient_matches_finite_difference() {
    let cfg = tiny_cfg();
    let mut rng = Rng::new(7);
    let enc = Encoder::new(cfg, &mut rng);
    let sig = SigReg::new(3, cfg.d, 5, &mut rng);
    let (ids, lens, b, l) = tiny_inputs();
    let d = cfg.d;
    let weights: Vec<f32> = (0..b * l * d)
        .map(|i| ((i as f32) * 0.37).sin() * 0.5)
        .collect();

    let loss_fn = |e: &Encoder| -> f32 {
        let (h, _) = e.forward(&ids, b, l);
        let mut loss = 0.0;
        for i in 0..h.len() {
            loss += h[i] * weights[i];
        }
        loss
    };

    let (h, cache) = enc.forward(&ids, b, l);
    let mut dh = weights.clone();
    let mut g = EncoderGrads::zero_like(&enc);
    enc.backward(&cache, &dh, &mut g);

    let mut fd = enc.clone();
    let eps = 1e-3f32;
    let pcount = fd.param_slices().len();
    let mut checked = 0;
    for pi in 0..pcount {
        let len = fd.param_slices()[pi].len();
        for j in 0..len {
            let orig = fd.param_slices()[pi][j];
            fd.param_slices()[pi][j] = orig + eps;
            let lp = loss_fn(&fd);
            fd.param_slices()[pi][j] = orig - eps;
            let lm = loss_fn(&fd);
            fd.param_slices()[pi][j] = orig;
            let numeric = (lp - lm) / (2.0 * eps);
            let analytic = g.param_slices()[pi][j];
            let denom = numeric.abs().max(analytic.abs()).max(1e-3);
            let rel = (numeric - analytic).abs() / denom;
            assert!(
                rel < 5e-2,
                "param group {} idx {} numeric {} analytic {} rel {}",
                pi,
                j,
                numeric,
                analytic,
                rel
            );
            checked += 1;
        }
    }
    assert!(checked > 100);
}

#[test]
fn predictor_and_head_gradients_match_finite_difference() {
    let cfg = tiny_cfg();
    let mut rng = Rng::new(11);
    let pred = Predictor::new(cfg.d, cfg.f, &mut rng);
    let head = ArHead::new(cfg.d, &mut rng);
    let b = 3;
    let h: Vec<f32> = (0..b * cfg.d).map(|i| ((i as f32) * 0.21).cos()).collect();
    let target: Vec<f32> = (0..b * cfg.d).map(|i| ((i as f32) * 0.17).sin()).collect();
    let tg: Vec<u16> = vec![3, 200, 17];
    let wlog: Vec<f32> = (0..b * VOCAB).map(|i| ((i as f32) * 0.013).sin()).collect();

    let loss_fn = |p: &Predictor, hd: &ArHead| -> f32 {
        let (out, _) = p.forward(&h, b);
        let (mse, _) = mse_mean(&out, &target);
        let logits = hd.forward(&h, b);
        let (ce, _, _) = ce_loss(&logits, &tg, b);
        mse + ce + out.iter().zip(wlog.iter()).map(|(a, b)| a * b).sum::<f32>()
    };

    let (out, pc) = pred.forward(&h, b);
    let (_, mut dp) = mse_mean(&out, &target);
    for i in 0..dp.len() {
        dp[i] += wlog[i];
    }
    let mut pg = PredictorGrads::zero_like(&pred);
    let _ = pred.backward(&pc, &dp, b, &mut pg);

    let logits = head.forward(&h, b);
    let (_, _, dl) = ce_loss(&logits, &tg, b);
    let mut hg = ArHeadGrads::zero_like(&head);
    let _ = head.backward(&h, &dl, b, &mut hg);

    let eps = 1e-2f32;
    let mut pfd = Predictor {
        d: pred.d,
        f: pred.f,
        w1: pred.w1.clone(),
        b1: pred.b1.clone(),
        w2: pred.w2.clone(),
        b2: pred.b2.clone(),
    };
    let hfd = ArHead {
        d: head.d,
        w: head.w.clone(),
        b: head.b.clone(),
    };
    let pcount = pfd.param_slices().len();
    for pi in 0..pcount {
        let len = pfd.param_slices()[pi].len();
        for j in 0..len {
            let orig = pfd.param_slices()[pi][j];
            pfd.param_slices()[pi][j] = orig + eps;
            let lp = loss_fn(&pfd, &hfd);
            pfd.param_slices()[pi][j] = orig - eps;
            let lm = loss_fn(&pfd, &hfd);
            pfd.param_slices()[pi][j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = pg.param_slices()[pi][j];
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
            assert!(rel < 2e-2, "predictor {} {} num {} ana {} rel {}", pi, j, num, ana, rel);
        }
    }

    let mut hfd2 = ArHead {
        d: head.d,
        w: head.w.clone(),
        b: head.b.clone(),
    };
    let hcount = hfd2.param_slices().len();
    for pi in 0..hcount {
        let len = hfd2.param_slices()[pi].len();
        for j in 0..len {
            let orig = hfd2.param_slices()[pi][j];
            hfd2.param_slices()[pi][j] = orig + eps;
            let lp = loss_fn(&pred, &hfd2);
            hfd2.param_slices()[pi][j] = orig - eps;
            let lm = loss_fn(&pred, &hfd2);
            hfd2.param_slices()[pi][j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = hg.param_slices()[pi][j];
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-2);
            assert!(rel < 5e-2, "head {} {} num {} ana {} rel {}", pi, j, num, ana, rel);
        }
    }
}

#[test]
fn sigreg_prefers_gaussian_over_collapsed() {
    let mut rng = Rng::new(3);
    let sig = SigReg::new(16, 8, 11, &mut rng);
    let n = 128;
    let gauss: Vec<f32> = (0..n * 8).map(|_| rng.normal()).collect();
    let collapsed = vec![0.01f32; n * 8];
    let (lg, dg) = sig.loss_grad(&gauss, n);
    let (lc, _) = sig.loss_grad(&collapsed, n);
    assert!(lg < lc, "gaussian {} should beat collapsed {}", lg, lc);
    assert!(dg.iter().any(|v| v.abs() > 1e-8));
    assert!(dg.iter().all(|v| v.is_finite()));
}

#[test]
fn ema_matches_closed_form() {
    let mut target = vec![vec![0.0f32; 3]];
    let source = vec![vec![1.0f32, 2.0, 3.0]];
    {
        let mut t: Vec<&mut [f32]> = target.iter_mut().map(|v| v.as_mut_slice()).collect();
        let s: Vec<&[f32]> = source.iter().map(|v| v.as_slice()).collect();
        for _ in 0..3 {
            ema_update(&mut t, &s, 0.5);
        }
    }
    for (i, v) in target[0].iter().enumerate() {
        let expect = (1.0 - 0.5f32.powi(3)) * source[0][i];
        assert!((v - expect).abs() < 1e-6);
    }
}

#[test]
fn ridge_probe_learns_separable_synthetic() {
    let n = 40;
    let d = 6;
    let classes = 3;
    let mut rng = Rng::new(9);
    let mut x = vec![0.0; n * d];
    let mut y = vec![0.0; n * classes];
    let mut labels = vec![0usize; n];
    for i in 0..n {
        let c = i % classes;
        labels[i] = c;
        y[i * classes + c] = 1.0;
        for j in 0..d {
            x[i * d + j] = rng.normal() * 0.1 + if j % classes == c { 3.0 } else { 0.0 };
        }
    }
    let (mean, std, w, b) = ridge_fit(&x, &y, n, d, classes, 1.0);
    let scores = ridge_scores(&x, n, d, &mean, &std, &w, &b, classes);
    assert_eq!(top1(&scores, &labels, n, classes), 1.0);
}

#[test]
fn causal_conv_does_not_leak_future() {
    let cfg = Config {
        d: 8,
        f: 12,
        blocks: 1,
        len_text: 6,
        len_target: 4,
    };
    let mut rng = Rng::new(5);
    let enc = Encoder::new(cfg, &mut rng);
    let b = 1;
    let l = 6;
    let ids: Vec<u16> = vec![10, 20, 30, 40, 50, 60];
    let (h_full, _) = enc.forward(&ids, b, l);
    for p in 1..l {
        let (h_pre, _) = enc.forward(&ids[..p], b, p);
        for j in 0..cfg.d {
            let a = h_full[(p - 1) * cfg.d + j];
            let c = h_pre[(p - 1) * cfg.d + j];
            assert!((a - c).abs() < 1e-5, "leak at position {} dim {}", p - 1, j);
        }
    }
}

#[test]
fn deterministic_same_seed() {
    let root = format!("{}/..", env!("CARGO_MANIFEST_DIR"));
    let ds = Dataset::load(
        &format!("{}/jepa/data/train.jsonl", root),
        &format!("{}/jepa/data/val.jsonl", root),
    );
    let cfg = Config {
        d: 8,
        f: 12,
        blocks: 1,
        len_text: 32,
        len_target: 24,
    };
    let a = run(Arm::Ar, 7, &ds, &cfg, 2, 4, 1e-3);
    let b = run(Arm::Ar, 7, &ds, &cfg, 2, 4, 1e-3);
    let strip = |s: String| s.rsplit_once('\t').unwrap().0.to_string();
    assert_eq!(strip(a.to_tsv()), strip(b.to_tsv()));
}

#[test]
fn json_reader_reads_corpus() {
    let root = format!("{}/..", env!("CARGO_MANIFEST_DIR"));
    let rows = load_jsonl(&format!("{}/jepa/data/val.jsonl", root));
    assert_eq!(rows.len(), 700);
    assert!(!rows[0].text.is_empty());
    assert!(!rows[0].tool.is_empty());
}

