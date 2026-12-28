"""Measurement for the latex organ, through run() and through ocr_image().

    python -m organ.latex.bench_loop --out DIR [--iam N] [--pages N]

Writes DIR/report.json and prints a summary. Cases:
  tex      markdown/txt/csv/tex inputs with known tricky content (compile gate)
  missing  absent file, blank image, unsupported type, empty request
  ocr      IAM handwriting lines (real), IAM lines stacked into pages
           (SYNTHETIC pages), and a printed page rendered from known text.
OCR scoring: word alignment against the gold text. A "wrong" word is a
hypothesis word with no exact gold match. Wrong words left unflagged are the
number that must stay near zero for the "do not invent" rule to hold.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import subprocess
import sys
import time
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

from .compile import compile_tex  # noqa: F401  (imported so a missing pdflatex fails early)
from .ocr import HTR_TRUST as HTR_TRUST_SHIPPED
from .ocr import ocr_image
from .organ import run

IAM_ROOT = "/data/agent-work/htr-eval"
CASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_cases")


def _edit_distance(a: str, b: str) -> int:
    from .metrics import edit_distance
    return edit_distance(a, b)


def _cer(ref: str, hyp: str) -> float:
    return _edit_distance(ref, hyp) / max(1, len(ref))


def word_ops(gold: List[str], hyp: List[str]) -> Tuple[int, int, int, List[bool]]:
    """Word-level Levenshtein. Returns (substitutions, deletions, insertions,
    matched flag per hypothesis word)."""
    n, m = len(gold), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gold[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    i, j = n, m
    subs = dels = ins = 0
    matched = [False] * m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if gold[i - 1] == hyp[j - 1] else 1):
            if gold[i - 1] == hyp[j - 1]:
                matched[j - 1] = True
            else:
                subs += 1
            i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dels += 1; i -= 1
        else:
            ins += 1; j -= 1
    return subs, dels, ins, matched


def score_words(gold: List[str], hyp: List[Tuple[str, bool]]) -> dict:
    """hyp: [(word, flagged)]. A wrong hypothesis word is one not aligned to a
    gold word (substitution or insertion). Deletions are gold words that were
    not read at all; they are counted in the error rate too."""
    hw = [w for w, _ in hyp]
    flags = [f for _, f in hyp]
    subs, dels, ins, matched = word_ops(gold, hw)
    wrong = [i for i, m in enumerate(matched) if not m]
    wrong_flagged = sum(1 for i in wrong if flags[i])
    flagged = sum(flags)
    errors = subs + dels + ins
    return {
        "gold_words": len(gold), "hyp_words": len(hw),
        "substitutions": subs, "deletions": dels, "insertions": ins,
        "wrong_unflagged": len(wrong) - wrong_flagged,
        "wrong_flagged": wrong_flagged,
        "flagged": flagged,
        "flag_precision": round(wrong_flagged / flagged, 3) if flagged else None,
        "flag_recall": round(wrong_flagged / len(wrong), 3) if wrong else None,
        "word_error_rate": round(errors / max(1, len(gold)), 3),
    }


def calibrate_handwriting(root: str = IAM_ROOT) -> dict:
    """Offline check of the HTR flag rule on recorded readings (no model run).
    Records: htr.jsonl (gold, htr_raw, htr_confidence) and tesseract.json
    (tess_text), both over the same IAM lines. The threshold is chosen on the
    even-indexed half and reported on the odd-indexed half."""
    from .ocr import _agreement_words
    base = os.path.join(root, "iam_lines")
    recs = [json.loads(l) for l in open(os.path.join(base, "htr.jsonl"), encoding="utf-8")]
    tess = {t["image"]: t["tess_text"] for t in json.load(open(os.path.join(base, "tesseract.json"), encoding="utf-8"))}
    rows = [(r["gold"], r["htr_raw"], float(r["htr_confidence"]), tess.get(r["image"], "")) for r in recs]
    tune, test = rows[0::2], rows[1::2]

    def run_rule(data, trust):
        tot = {"gold": 0, "hyp": 0, "subs": 0, "dels": 0, "ins": 0, "wrong": 0, "wrong_unflagged": 0,
               "flagged": 0, "wrong_flagged": 0}
        for gold, hraw, conf, tt in data:
            words = _agreement_words_with(hraw, tt, conf, trust)
            s, dl, ins, matched = word_ops(gold.split(), [w.text for w in words])
            tot["gold"] += len(gold.split()); tot["hyp"] += len(words)
            tot["subs"] += s; tot["dels"] += dl; tot["ins"] += ins
            for i, w in enumerate(words):
                if not matched[i]:
                    tot["wrong"] += 1
                    if w.flagged:
                        tot["wrong_flagged"] += 1
                    else:
                        tot["wrong_unflagged"] += 1
                if w.flagged:
                    tot["flagged"] += 1
        return {"gold_words": tot["gold"], "hyp_words": tot["hyp"],
                "word_error_rate": round((tot["subs"] + tot["dels"] + tot["ins"]) / max(1, tot["gold"]), 3),
                "deletions": tot["dels"],
                "wrong_unflagged": tot["wrong_unflagged"],
                "wrong_unflagged_rate": round(tot["wrong_unflagged"] / max(1, tot["hyp"]), 4),
                "flag_rate": round(tot["flagged"] / max(1, tot["hyp"]), 3),
                "flag_precision": round(tot["wrong_flagged"] / max(1, tot["flagged"]), 3),
                "flag_recall": round(tot["wrong_flagged"] / max(1, tot["wrong"]), 3)}

    def _agreement_words_with(hraw, tt, conf, trust):
        import organ.latex.ocr as o
        saved = o.HTR_TRUST
        o.HTR_TRUST = trust
        try:
            return o._agreement_words(hraw, tt, conf)
        finally:
            o.HTR_TRUST = saved

    grid = [0.0, 0.8, 0.9, 0.95]
    # Rule: the lowest trust level whose wrong-unflagged rate on the tuning half
    # is at most TARGET. Lower trust leaves more words unflagged.
    target = 0.01
    ok = [t for t in grid if run_rule(tune, t)["wrong_unflagged_rate"] <= target]
    chosen = min(ok) if ok else max(grid)
    return {"grid": {str(t): {"tune": run_rule(tune, t), "test": run_rule(test, t)} for t in grid},
            "target_wrong_unflagged_rate": target, "chosen_on_tune": chosen,
            "shipped": HTR_TRUST_SHIPPED}


def _ocr_hyp(path: str, use_htr: bool = True) -> List[Tuple[str, bool]]:
    page = ocr_image(path, use_htr=use_htr)
    out: List[Tuple[str, bool]] = []
    for ln in page.lines:
        for w in ln.words:
            out.append((w.text, w.flagged))
    return out


def _stack_page(lines: List[Image.Image], out_path: str) -> None:
    pad = 24
    width = max(im.width for im in lines) + 2 * pad
    height = sum(im.height + pad for im in lines) + pad
    canvas = Image.new("L", (width, height), 255)
    y = pad
    for im in lines:
        canvas.paste(im.convert("L"), (pad, y))
        y += im.height + pad
    canvas.save(out_path)


def _printed_page(text: str, out_path: str) -> None:
    font = None
    for cand in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(cand):
            font = ImageFont.truetype(cand, 30)
            break
    font = font or ImageFont.load_default()
    lines = text.split("\n")
    img = Image.new("L", (1700, 60 * len(lines) + 120), 255)
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        d.text((60, 60 + 60 * i), l, fill=0, font=font)
    img.save(out_path)


def build_cases(root: str, n_iam: int, n_pages: int) -> dict:
    os.makedirs(root, exist_ok=True)
    rng = random.Random(7)
    manifest = [json.loads(l) for l in open(os.path.join(IAM_ROOT, "iam_lines", "manifest.jsonl"))]
    rng.shuffle(manifest)
    cases: dict = {"iam_lines": [], "iam_pages": [], "printed": []}
    for rec in manifest[:n_iam]:
        cases["iam_lines"].append({"image": os.path.join(IAM_ROOT, rec["image"]), "gold": rec["gold"]})
    pool = manifest[n_iam:]
    for p in range(n_pages):
        group = pool[p * 8:(p + 1) * 8]
        if len(group) < 8:
            break
        ims = [Image.open(os.path.join(IAM_ROOT, r["image"])) for r in group]
        out = os.path.join(root, f"synthetic_page_{p}.png")
        _stack_page(ims, out)
        cases["iam_pages"].append({"image": out, "gold": "\n".join(r["gold"] for r in group),
                                   "synthetic": True})
    printed = ("Meeting notes for the budget review.\n"
               "Costs rose 12 percent in March, mostly in travel.\n"
               "Action: Ana to send the revised sheet by Friday.\n"
               "Open question: whether the grant covers the lab fees.")
    out = os.path.join(root, "printed_page.png")
    _printed_page(printed, out)
    cases["printed"].append({"image": out, "gold": printed})
    return cases


def run_ocr_cases(cases: dict, use_htr: bool = True) -> dict:
    res: dict = {}
    for name in ("iam_lines", "iam_pages", "printed"):
        rows = []
        agg = {"gold": 0, "errors": 0, "dels": 0, "wrong": 0, "wrong_unfl": 0, "wrong_fl": 0,
               "flagged": 0, "hyp": 0, "chars": 0, "char_err": 0}
        for c in cases[name]:
            t0 = time.time()
            hyp = _ocr_hyp(c["image"], use_htr=use_htr)
            gold_words = c["gold"].split()
            s = score_words(gold_words, hyp)
            hyp_text = " ".join(w for w, _ in hyp)
            s["cer"] = round(_cer(c["gold"], hyp_text), 3)
            s["seconds"] = round(time.time() - t0, 1)
            s["image"] = os.path.basename(c["image"])
            rows.append(s)
            agg["gold"] += s["gold_words"]
            agg["errors"] += s["substitutions"] + s["deletions"] + s["insertions"]
            agg["dels"] += s["deletions"]
            agg["wrong"] += s["wrong_flagged"] + s["wrong_unflagged"]
            agg["wrong_unfl"] += s["wrong_unflagged"]
            agg["wrong_fl"] += s["wrong_flagged"]
            agg["flagged"] += s["flagged"]
            agg["hyp"] += s["hyp_words"]
            agg["chars"] += len(c["gold"])
            agg["char_err"] += _edit_distance(c["gold"], hyp_text)
        res[name] = {
            "cases": len(rows),
            "gold_words": agg["gold"],
            "word_error_rate": round(agg["errors"] / max(1, agg["gold"]), 3),
            "deletion_rate": round(agg["dels"] / max(1, agg["gold"]), 3),
            "cer": round(agg["char_err"] / max(1, agg["chars"]), 3),
            "wrong_unflagged": agg["wrong_unfl"],
            "wrong_unflagged_rate_of_output_words": round(agg["wrong_unfl"] / max(1, agg["hyp"]), 4),
            "flagged": agg["flagged"],
            "flag_rate": round(agg["flagged"] / max(1, agg["hyp"]), 3),
            "flag_precision": round(agg["wrong_fl"] / agg["flagged"], 3) if agg["flagged"] else None,
            "flag_recall": round(agg["wrong_fl"] / max(1, agg["wrong"]), 3),
            "rows": rows,
        }
    return res


def run_tex_cases(outroot: str) -> dict:
    cdir = CASE_DIR
    files = sorted(os.path.join(cdir, f) for f in os.listdir(cdir)
                   if f.endswith((".md", ".txt", ".csv", ".tex"))) if os.path.isdir(cdir) else []
    rows = []
    for f in files:
        r = run(None, [f], outdir=os.path.join(outroot, os.path.basename(f).replace(".", "_")))
        it = r["items"][0]
        rows.append({"file": os.path.basename(f), "status": r["status"], "item_status": it.get("status"),
                     "errors": it.get("errors", [])[:2], "repairs": it.get("repairs", []),
                     "nonascii_missing_from_pdf": (it.get("fidelity") or {}).get("nonascii_missing_from_pdf")})
    ok = sum(1 for r in rows if r["status"] == "done")
    return {"n": len(rows), "done": ok, "compile_rate": round(ok / max(1, len(rows)), 3), "rows": rows}


def run_missing_cases(outroot: str) -> dict:
    os.makedirs(outroot, exist_ok=True)
    blank = os.path.join(outroot, "blank.png")
    Image.new("L", (800, 200), 255).save(blank)
    bad = os.path.join(outroot, "unknown.xyz")
    open(bad, "w").write("x")
    cases = {
        "absent_file": run(None, ["/nope/missing.md"], outdir=os.path.join(outroot, "m1")),
        "blank_image": run(None, [blank], outdir=os.path.join(outroot, "m2")),
        "unsupported_type": run(None, [bad], outdir=os.path.join(outroot, "m3")),
        "empty_request": run("", None, outdir=os.path.join(outroot, "m4")),
        "chat_request_no_source": run("please write my thesis on rivers", None, outdir=os.path.join(outroot, "m5")),
        "request_with_math": run("Show $E=mc^2$ and\n\n$$\\int_0^1 x\\,dx$$\n", None, outdir=os.path.join(outroot, "m6")),
    }
    return {k: {"status": v["status"], "text": v["text"], "produced": len(v["produced"])}
            for k, v in cases.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iam", type=int, default=12)
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--no-htr", action="store_true", help="Tesseract only (no HTR head)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    report = {"tex": run_tex_cases(os.path.join(a.out, "tex")),
              "missing": run_missing_cases(os.path.join(a.out, "missing")),
              "handwriting_calibration": calibrate_handwriting()}
    if not a.skip_ocr:
        cases = build_cases(os.path.join(a.out, "ocr_inputs"), a.iam, a.pages)
        report["ocr"] = run_ocr_cases(cases, use_htr=not a.no_htr)
        report["ocr_engines"] = "tesseract" if a.no_htr else "tesseract+htr"
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) and "rows" in v
               else v for k, v in report.items()}
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
