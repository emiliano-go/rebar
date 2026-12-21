//! CLI: one run per invocation, plus an aggregate mode that applies the
//! pre-registered decision rule.

use jepa_proto::experiment::{run, Arm, Dataset};
use jepa_proto::model::Config;
use std::collections::BTreeMap;
use std::path::Path;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn arg_f32(args: &[String], name: &str, default: f32) -> f32 {
    arg(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn arg_usize(args: &[String], name: &str, default: usize) -> usize {
    arg(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let train = arg(&args, "--train").unwrap_or_else(|| {
        format!("{}/../jepa/data/train.jsonl", env!("CARGO_MANIFEST_DIR"))
    });
    let val = arg(&args, "--val").unwrap_or_else(|| {
        format!("{}/../jepa/data/val.jsonl", env!("CARGO_MANIFEST_DIR"))
    });

    if let Some(dir) = arg(&args, "--aggregate") {
        aggregate(&dir);
        return;
    }

    let arm = Arm::from_name(&arg(&args, "--arm").unwrap_or_else(|| "ar".into()))
        .expect("unknown arm");
    let seed: u64 = arg(&args, "--seed")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1234);
    let steps = arg_usize(&args, "--steps", 384);
    let batch = arg_usize(&args, "--batch", 24);
    let lr = arg_f32(&args, "--lr", 1e-3);
    let d = arg_usize(&args, "--d", 48);
    let f = arg_usize(&args, "--f", 96);
    let blocks = arg_usize(&args, "--blocks", 2);
    let cfg = Config {
        d,
        f,
        blocks,
        len_text: 96,
        len_target: 64,
    };

    let ds = Dataset::load(&train, &val);
    let res = run(arm, seed, &ds, &cfg, steps, batch, lr);
    let line = res.to_tsv();
    if let Some(out) = arg(&args, "--out") {
        let dir = Path::new(&out);
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!("{}-{}.tsv", res.arm, seed));
        std::fs::write(path, format!("{}\n", line)).unwrap();
    }
    println!("{}", line);
}

#[derive(Clone)]
struct Rec {
    arm: String,
    seed: u64,
    v: [f32; 8], // p1_ta, p1_tool, r3_ta, pair_r1, bpb, pr, min_std, sig
    params: usize,
    secs: f32,
}

fn mean(xs: &[f32]) -> f32 {
    let xs: Vec<f32> = xs.iter().cloned().filter(|x| x.is_finite()).collect();
    if xs.is_empty() {
        f32::NAN
    } else {
        xs.iter().sum::<f32>() / xs.len() as f32
    }
}

fn aggregate(dir: &str) {
    let mut recs: Vec<Rec> = Vec::new();
    for entry in std::fs::read_dir(dir).expect("read results dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("tsv") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 12 {
                continue;
            }
            recs.push(Rec {
                arm: f[0].to_string(),
                seed: f[1].parse().unwrap(),
                v: [
                    f[2].parse().unwrap_or(f32::NAN),
                    f[3].parse().unwrap_or(f32::NAN),
                    f[4].parse().unwrap_or(f32::NAN),
                    f[5].parse().unwrap_or(f32::NAN),
                    f[6].parse().unwrap_or(f32::NAN),
                    f[7].parse().unwrap_or(f32::NAN),
                    f[8].parse().unwrap_or(f32::NAN),
                    f[9].parse().unwrap_or(f32::NAN),
                ],
                params: f[10].parse().unwrap(),
                secs: f[11].parse().unwrap(),
            });
        }
    }
    recs.sort_by(|a, b| a.arm.cmp(&b.arm).then(a.seed.cmp(&b.seed)));
    let mut by: BTreeMap<String, Vec<&Rec>> = BTreeMap::new();
    for r in &recs {
        by.entry(r.arm.clone()).or_default().push(r);
    }

    println!("arm\tn\tp1_ta\tp1_tool\tr3_ta\tpair_r1\tbpb\tpr\tmin_std\tsig\tparams\tsecs");
    for (arm, rs) in &by {
        let col = |i: usize| -> Vec<f32> { rs.iter().map(|r| r.v[i]).collect() };
        println!(
            "{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.2}\t{:.4}\t{:.2}\t{}\t{:.1}",
            arm,
            rs.len(),
            mean(&col(0)),
            mean(&col(1)),
            mean(&col(2)),
            mean(&col(3)),
            mean(&col(4)),
            mean(&col(5)),
            mean(&col(6)),
            mean(&col(7)),
            rs[0].params,
            rs.iter().map(|r| r.secs).sum::<f32>() / rs.len() as f32
        );
    }
    for (arm, rs) in &by {
        let p1: Vec<String> = rs.iter().map(|r| format!("{:.4}", r.v[0])).collect();
        println!("seeds {} p1_ta: {}", arm, p1.join(", "));
    }

    // Pre-registered decision rule.
    let get = |arm: &str, i: usize| -> Vec<f32> {
        by.get(arm).map(|rs| rs.iter().map(|r| r.v[i]).collect()).unwrap_or_default()
    };
    let ar = mean(&get("ar", 0));
    let ar_j = mean(&get("ar_jepa", 0));
    let jepa = mean(&get("jepa", 0));
    let ctrl = mean(&get("ar_ctrl", 0));
    let ar_bpb = mean(&get("ar", 4));
    let arj_bpb = mean(&get("ar_jepa", 4));
    let ar_seeds = get("ar", 0);
    let arj_seeds = get("ar_jepa", 0);
    let positive = ar_seeds
        .iter()
        .zip(arj_seeds.iter())
        .filter(|(a, b)| b > a)
        .count();
    let k1 = ["jepa", "ar_jepa"]
        .iter()
        .any(|a| get(a, 5).iter().any(|&pr| pr < 8.0) || get(a, 6).iter().any(|&s| s < 0.02));
    let k2 = (ar_j - ar) >= 3.0 && positive >= 2 && (ctrl - ar) < 1.0;
    let k3 = (arj_bpb - ar_bpb) <= 0.05;
    let k4 = jepa >= ar - 3.0;
    println!("\nDECISION");
    println!("ar p1_ta={:.4}  ar_jepa={:.4}  jepa={:.4}  ar_ctrl={:.4}", ar, ar_j, jepa, ctrl);
    println!("delta(ar_jepa-ar)={:+.2}pp  delta(ar_ctrl-ar)={:+.2}pp  delta(jepa-ar)={:+.2}pp  positive_seeds={}/{}", (ar_j - ar) * 100.0, (ctrl - ar) * 100.0, (jepa - ar) * 100.0, positive, ar_seeds.len());
    println!("bpb ar={:.4} ar_jepa={:.4} delta={:+.4}", ar_bpb, arj_bpb, arj_bpb - ar_bpb);
    println!("K1 collapse_kill={} K2 primary_go={} K3 bpb_guard={} K4 jepa_viable={}", k1, k2, k3, k4);
    if !k1 && k2 && k3 {
        println!("VERDICT: GO - test further at 10-100M organ scale (not adopt)");
    } else {
        println!("VERDICT: NO-GO / KILL at this scale");
    }
}
