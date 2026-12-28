"""Evaluates one reader setup on CPU with the same procedure for every setup.

Modes:
    legacy  per-organelle checkpoints models/reasoner_heads/{extractor,planner}.pt (each its own
            fine-tuned e5 copy, last layer, MLP head; the pre-fcdcd2ba architecture)
    frozen  one frozen e5 + WordHeads from models/reasoner_heads/*_head.pt (fcdcd2ba)
    joint   one fine-tuned e5 + WordHeads from the --dir (default models/reasoner_heads/joint)

Phases:
    f1     thresholds calibrated on the even-indexed half of the unseen-word test set, F1 reported
           on the odd-indexed half (`word`) and on the `fam` and `both` test sets, as in the
           train_* scripts. --write-calibration writes <dir>/{extractor,planner}_calibration.json
           so model/reader_heads.load() can read the joint directory.
    bench  CPU only, one sentence per call: resident memory after load and median latency of
           extract (extract_test_both sentences) and plan (plan_test_both questions).

Run: .venv/bin/python training/reasoner/eval_reader.py --mode joint --phase f1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import train_extract as ex_mod  # noqa: E402
import train_plan as pl_mod  # noqa: E402
from common import (DATA, ENCODER, EXTRACT_TAGS, MODELS, PLAN_TAGS, VALUE_TYPES,  # noqa: E402
                    WordHead, encode, read_jsonl)


class LegacyTagger(nn.Module):
    """The per-organelle model before fcdcd2ba (git show fcdcd2ba^:training/reasoner/common.py)."""

    def __init__(self, n_tags: int, n_types: int = 0):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        hidden = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.tag = nn.Linear(hidden, n_tags)
        self.typ = nn.Linear(hidden, n_types) if n_types else None

    def forward(self, input_ids, attention_mask, word_index):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = word_index.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1))
        g = self.drop(h.gather(1, idx))
        return self.tag(g), (self.typ(g) if self.typ is not None else None)


class Runner:
    """probs(task, rows) -> per row (tag_probs, type_probs), the format train_* decode takes."""

    def __init__(self, mode: str, base: Path, device: torch.device):
        self.mode, self.device = mode, device
        self.tok = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
        if mode == "legacy":
            ex_ck = torch.load(base / "extractor.pt", map_location="cpu", weights_only=False)
            pl_ck = torch.load(base / "planner.pt", map_location="cpu", weights_only=False)
            assert ex_ck["tags"] == EXTRACT_TAGS and pl_ck["tags"] == PLAN_TAGS
            self.ex = LegacyTagger(len(EXTRACT_TAGS), len(VALUE_TYPES))
            self.ex.load_state_dict(ex_ck["state_dict"])
            self.pl = LegacyTagger(len(PLAN_TAGS), 0)
            self.pl.load_state_dict(pl_ck["state_dict"])
            self.ex.to(device).eval()
            self.pl.to(device).eval()
            return
        weights = base / "encoder.pt"
        ck0 = torch.load(base / "extractor_head.pt", map_location="cpu", weights_only=False)
        layers = tuple(ck0["layers"])
        self.enc = common.SharedEncoder(ENCODER, device=str(device), layers=layers,
                                        weights=str(weights) if weights.exists() else None)
        self.heads = {}
        for name, n_tags, n_types in (("extractor", len(EXTRACT_TAGS), len(VALUE_TYPES)),
                                      ("planner", len(PLAN_TAGS), 0)):
            ck = torch.load(base / f"{name}_head.pt", map_location="cpu", weights_only=False)
            assert ck["encoder"] == ENCODER and tuple(ck["layers"]) == layers
            head = WordHead(self.enc.feature_dim, n_tags, n_types, width=ck["width"],
                            context=ck["context"])
            head.load_state_dict(ck["state_dict"])
            self.heads[name] = head.to(device).eval()
        self.enc.to(device).eval()

    @torch.no_grad()
    def probs(self, task: str, rows: list[dict]):
        if self.mode == "legacy":
            model = self.ex if task == "extract" else self.pl
            out = []
            for k in range(0, len(rows), 64):
                chunk = rows[k:k + 64]
                enc, wi = encode(self.tok, [r["words"] for r in chunk])
                tag_l, typ_l = model(enc["input_ids"].to(self.device),
                                     enc["attention_mask"].to(self.device), wi.to(self.device))
                tp = torch.softmax(tag_l, -1).cpu()
                ty = torch.softmax(typ_l, -1).cpu() if typ_l is not None else None
                for b, r in enumerate(chunk):
                    tags_p = [tp[b, w].tolist() if wi[b, w] >= 0 else None
                              for w in range(len(r["words"]))]
                    types_p = None
                    if ty is not None:
                        types_p = [ty[b, w].tolist() if wi[b, w] >= 0 else None
                                   for w in range(len(r["words"]))]
                    out.append((tags_p, types_p))
            return out
        head = self.heads["extractor" if task == "extract" else "planner"]
        return common.predict(head, self.enc, self.tok, rows, self.device)


def f1_phase(runner: Runner, write_dir: Path | None) -> dict:
    res = {"mode": runner.mode}
    ex_all = read_jsonl(DATA / "extract_test_word.jsonl")
    ex_cal, ex_word = ex_all[0::2], ex_all[1::2]
    ex_cal_raw = runner.probs("extract", ex_cal)
    ex_thr = ex_mod.calibrate([ex_mod.decode(r["words"], tp, ty)
                               for r, (tp, ty) in zip(ex_cal, ex_cal_raw)], ex_cal)
    pl_all = read_jsonl(DATA / "plan_test_word.jsonl")
    pl_cal, pl_word = pl_all[0::2], pl_all[1::2]
    pl_thr = pl_mod.calibrate(
        [(tp, None) for tp, _ in runner.probs("plan", pl_cal)], pl_cal)
    res["extract_threshold"], res["plan_threshold"] = round(ex_thr, 3), round(pl_thr, 3)
    for name in ("word", "fam", "both"):
        rows = ex_word if name == "word" else read_jsonl(DATA / f"extract_test_{name}.jsonl")
        raw = runner.probs("extract", rows)
        preds = [ex_mod.decode(r["words"], tp, ty) for r, (tp, ty) in zip(rows, raw)]
        res[f"extract_{name}"] = ex_mod.score(preds, rows, ex_thr)
        print(f"extract {name}", res[f"extract_{name}"], flush=True)
    for name in ("word", "fam", "both"):
        rows = pl_word if name == "word" else read_jsonl(DATA / f"plan_test_{name}.jsonl")
        raw = runner.probs("plan", rows)
        preds = [pl_mod.decode(r["words"], tp, pl_thr) for r, (tp, _) in zip(rows, raw)]
        res[f"plan_{name}"] = pl_mod.score(preds, rows)
        print(f"plan {name}", res[f"plan_{name}"], flush=True)
    if write_dir is not None:
        write_dir.mkdir(parents=True, exist_ok=True)
        ex_out = {"threshold": ex_thr, **{f"test_{n}": res[f"extract_{n}"]
                                         for n in ("word", "fam", "both")}}
        pl_out = {"threshold": pl_thr, **{f"test_{n}": res[f"plan_{n}"]
                                         for n in ("word", "fam", "both")}}
        (write_dir / "extractor_calibration.json").write_text(json.dumps(ex_out, indent=2) + "\n")
        (write_dir / "planner_calibration.json").write_text(json.dumps(pl_out, indent=2) + "\n")
        print(f"wrote calibration to {write_dir}", flush=True)
    return res


def rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    return float("nan")


def bench_phase(runner: Runner, thr_ex: float, thr_pl: float) -> dict:
    res = {"mode": runner.mode, "rss_after_load_mb": rss_mb(), "cpu_threads": torch.get_num_threads()}
    ex_rows = read_jsonl(DATA / "extract_test_both.jsonl")[:100]
    pl_rows = read_jsonl(DATA / "plan_test_both.jsonl")[:100]
    for r in ex_rows[:5]:
        runner.probs("extract", [r])
    for r in pl_rows[:5]:
        runner.probs("plan", [r])
    ex_t, pl_t = [], []
    for r in ex_rows:
        t = time.perf_counter()
        tp, ty = runner.probs("extract", [r])[0]
        ex_mod.decode(r["words"], tp, ty)
        ex_t.append((time.perf_counter() - t) * 1000)
    for r in pl_rows:
        t = time.perf_counter()
        tp, _ = runner.probs("plan", [r])[0]
        pl_mod.decode(r["words"], tp, thr_pl)
        pl_t.append((time.perf_counter() - t) * 1000)
    res["extract_ms_median"] = round(statistics.median(ex_t), 1)
    res["plan_ms_median"] = round(statistics.median(pl_t), 1)
    res["rss_after_bench_mb"] = rss_mb()
    res["peak_rss_mb"] = round(
        int([l for l in open("/proc/self/status") if l.startswith("VmHWM:")][0].split()[1]) / 1024, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("legacy", "frozen", "joint"), required=True)
    ap.add_argument("--phase", choices=("f1", "bench"), required=True)
    ap.add_argument("--dir", default=None, help="checkpoint dir (default per mode)")
    ap.add_argument("--write-calibration", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    base = Path(args.dir) if args.dir else (MODELS / "joint" if args.mode == "joint" else MODELS)
    device = torch.device(args.device)
    if args.phase == "f1":
        runner = Runner(args.mode, base, device)
        res = f1_phase(runner, base if args.write_calibration else None)
        print(json.dumps(res, indent=2))
    else:
        runner = Runner(args.mode, base, torch.device("cpu"))
        cal = json.loads((base / "extractor_calibration.json").read_text()) \
            if args.mode != "legacy" else {"threshold": 0.0}
        pl_cal = json.loads((base / "planner_calibration.json").read_text()) \
            if args.mode != "legacy" else {"threshold": 0.0}
        print(json.dumps(bench_phase(runner, cal["threshold"], pl_cal["threshold"]), indent=2))


if __name__ == "__main__":
    main()
