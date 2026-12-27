"""Measure the pretrained detectors (model/detect.py) on the local Open Images V7 subset.

No training. Thresholds are calibrated on train-split images and everything reported is
measured on held-out images.

  run_detectors.py detect  dfine|owl-int8|owl-fp32 --split heldout --n 200 --out FILE
  run_detectors.py score   FILE [--threshold T]
  run_detectors.py gate --n 100 --out FILE
  run_detectors.py latency dfine|owl-int8|owl-fp32 --threads 4 --n 10

``score`` reports mAP@0.5 twice: over every image (pessimistic: Open Images does not box
every object, so a correct box with no annotation counts as wrong) and only over images
where that class is annotated (optimistic). Group boxes are neither hits nor misses.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

DATA = Path("/data/agent-work/vision-data/oi-v7-subset")
FLOOR = 0.05  # detections are saved down to this score

#: Open Images class name -> COCO class name (as model.detect spells it).
OI_TO_COCO = {
    **{n: "person" for n in ("Person", "Man", "Woman", "Boy", "Girl")},
    **{n: n.lower() for n in (
        "Bicycle", "Car", "Bus", "Train", "Truck", "Boat", "Traffic light", "Fire hydrant",
        "Stop sign", "Parking meter", "Bench", "Bird", "Cat", "Dog", "Horse", "Sheep",
        "Elephant", "Bear", "Zebra", "Giraffe", "Backpack", "Umbrella", "Handbag", "Tie",
        "Suitcase", "Snowboard", "Kite", "Baseball bat", "Baseball glove", "Skateboard",
        "Surfboard", "Tennis racket", "Bottle", "Wine glass", "Fork", "Knife", "Spoon",
        "Bowl", "Banana", "Apple", "Sandwich", "Orange", "Broccoli", "Carrot", "Hot dog",
        "Pizza", "Cake", "Chair", "Bed", "Toilet", "Laptop", "Oven", "Toaster", "Sink",
        "Refrigerator", "Book", "Clock", "Vase", "Scissors", "Teddy bear", "Toothbrush")},
    "Motorcycle": "motorbike", "Airplane": "aeroplane", "Cattle": "cow",
    "Flying disc": "frisbee", "Ski": "skis", "Ball": "sports ball", "Football": "sports ball",
    "Tennis ball": "sports ball", "Golf ball": "sports ball", "Rugby ball": "sports ball",
    "Volleyball (Ball)": "sports ball", "Coffee cup": "cup", "Mug": "cup",
    "Kitchen knife": "knife", "Mixing bowl": "bowl", "Submarine sandwich": "sandwich",
    "Doughnut": "donut", "Couch": "sofa", "Sofa bed": "sofa", "Studio couch": "sofa",
    "Loveseat": "sofa", "Houseplant": "pottedplant", "Table": "diningtable",
    "Kitchen & dining room table": "diningtable", "Television": "tvmonitor",
    "Computer monitor": "tvmonitor", "Computer mouse": "mouse", "Remote control": "remote",
    "Computer keyboard": "keyboard", "Mobile phone": "cell phone",
    "Microwave oven": "microwave", "Wall clock": "clock", "Alarm clock": "clock",
    "Hair dryer": "hair drier",
}


def records(split: str, n: int, seed: int = 0) -> tuple[list, dict]:
    sel = json.loads((DATA / "selection.json").read_text())
    rows = [r for r in sel["images"]
            if r["split"] == split and (DATA / "images" / f"{r['id']}.jpg").is_file()]
    rows.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:n], sel["label_names"]


def target(name: str) -> str:
    """The class a box is scored under: the COCO class, else the Open Images word."""
    return OI_TO_COCO.get(name, name.lower())


def queries(rows: list, names: dict) -> tuple[list[str], list[str]]:
    """(COCO classes annotated in rows, other words with at least 5 boxes)."""
    from model.detect import COCO

    count: dict[str, int] = {}
    for r in rows:
        for b in r["boxes"]:
            if not b["group"]:
                t = target(names[b["label"]])
                count[t] = count.get(t, 0) + 1
    closed = sorted(t for t in count if t in COCO)
    # words the COCO table would route to D-FINE are not "other words"
    from model.detect import coco_class

    other = sorted(t for t, c in count.items() if c >= 5 and t not in COCO and not coco_class(t))
    return closed, other


def run_model(kind: str, pil, words: list[str], min_score: float):
    from model import detect as det

    if kind == "dfine":
        return det.dfine_boxes(pil, min_score=min_score)
    return det.owl_boxes(pil, words, min_score=min_score, int8=kind == "owl-int8")


def cmd_detect(a) -> None:
    from model import detect as det

    rows, names = records(a.split, a.n)
    closed, other = queries(rows, names)
    words = closed + other
    found = {}
    t0 = time.time()
    for i, r in enumerate(rows):
        pil = det.open_image(DATA / "images" / f"{r['id']}.jpg")
        w, h = pil.size
        found[r["id"]] = [[lab, s, x0 / w, y0 / h, x1 / w, y1 / h]
                          for lab, s, x0, y0, x1, y1 in run_model(a.model, pil, words, FLOOR)]
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
            Path(a.out).write_text(json.dumps({"model": a.model, "split": a.split,
                                               "n": a.n, "dets": found}))
    Path(a.out).write_text(json.dumps({"model": a.model, "split": a.split, "n": a.n,
                                       "dets": found}))


def truth(rows: list, names: dict):
    """class -> image -> boxes, and the same for group boxes."""
    from model.detect import _iou

    gts: dict = {}
    groups: dict = {}
    for r in rows:
        for b in r["boxes"]:
            t = target(names[b["label"]])
            store = groups if b["group"] else gts
            boxes = store.setdefault(t, {}).setdefault(r["id"], [])
            # one object boxed as both "Person" and "Man" is one object
            if not any(_iou(b["box"], o) > 0.8 for o in boxes):
                boxes.append(b["box"])
    return gts, groups


def match(dets: list, gts: dict, groups: dict) -> list[tuple[float, bool]]:
    """(score, hit) per detection, greedy by score; detections on a group box are dropped."""
    from model.detect import _iou

    used: dict = {}
    out = []
    for img, score, box in sorted(dets, key=lambda d: -d[1]):
        best, bj = 0.5, -1
        for j, g in enumerate(gts.get(img, [])):
            v = _iou(box, g)
            if v >= best and (img, j) not in used:
                best, bj = v, j
        if bj >= 0:
            used[(img, bj)] = True
            out.append((score, True))
            continue
        area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
        if any(max(0, min(box[2], g[2]) - max(box[0], g[0]))
               * max(0, min(box[3], g[3]) - max(box[1], g[1])) / area > 0.5
               for g in groups.get(img, [])):
            continue
        out.append((score, False))
    return out


def ap(pairs: list[tuple[float, bool]], n_gt: int) -> float:
    pairs = sorted(pairs, key=lambda p: -p[0])
    hit = np.array([p[1] for p in pairs], dtype=float)
    tp, fp = np.cumsum(hit), np.cumsum(1 - hit)
    rec = np.concatenate([[0.0], tp / n_gt, [1.0]])
    pre = np.concatenate([[0.0], tp / np.maximum(tp + fp, 1e-9), [0.0]])
    pre = np.maximum.accumulate(pre[::-1])[::-1]
    idx = np.where(rec[1:] != rec[:-1])[0]
    return float(np.sum((rec[idx + 1] - rec[idx]) * pre[idx + 1]))


def evaluate(dets_by_img: dict, rows: list, names: dict, classes: list[str],
             threshold: float) -> dict:
    gts, groups = truth(rows, names)
    aps_all, aps_ann = [], []
    n_gt = hit_any = hit_thr = shown = 0
    for c in classes:
        g = gts.get(c, {})
        total = sum(len(v) for v in g.values())
        if not total:
            continue
        dets = [(img, s, box) for img, ds in dets_by_img.items()
                for lab, s, *box in ds if lab == c]
        pairs = match(dets, g, groups.get(c, {}))
        ann = match([d for d in dets if d[0] in g], g, groups.get(c, {}))
        aps_all.append(ap(pairs, total))
        aps_ann.append(ap(ann, total))
        n_gt += total
        hit_any += sum(h for _, h in pairs)
        hit_thr += sum(h for s, h in pairs if s >= threshold)
        shown += sum(1 for s, _ in pairs if s >= threshold)
    recall = hit_thr / max(n_gt, 1)
    precision = hit_thr / max(shown, 1)
    return {"classes": len(aps_all), "gt_boxes": n_gt,
            "mAP50_all_images": round(float(np.mean(aps_all)), 3),
            "mAP50_annotated_images": round(float(np.mean(aps_ann)), 3),
            "recall50_any_score": round(hit_any / max(n_gt, 1), 3),
            "threshold": threshold, "recall50_at_threshold": round(recall, 3),
            "precision_at_threshold_floor": round(precision, 3),
            "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3)}


def cmd_score(a) -> None:
    from model import detect as det

    run = json.loads(Path(a.file).read_text())
    rows, names = records(run["split"], run["n"])
    rows = [r for r in rows if r["id"] in run["dets"]]
    run["dets"] = {r["id"]: run["dets"][r["id"]] for r in rows}
    closed, other = queries(*records(run["split"], run["n"]))
    default = det.DFINE_MIN_SCORE if run["model"] == "dfine" else det.OWL_MIN_SCORE
    sets = {"coco": closed} if run["model"] == "dfine" else {"coco": closed, "other": other}
    out = {"model": run["model"], "split": run["split"], "images": len(rows)}
    for key, classes in sets.items():
        out[key] = evaluate(run["dets"], rows, names, classes, a.threshold or default)
        if a.sweep:
            out[key + "_sweep"] = {
                t: {k: v for k, v in evaluate(run["dets"], rows, names, classes, t).items()
                    if k in ("recall50_at_threshold", "precision_at_threshold_floor", "f1")}
                for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7)}
    print(json.dumps(out, indent=1))


def gate_items(rows: list, names: dict) -> list[dict]:
    """One presence, one count and one absent-object question per photo with a COCO box."""
    from model.detect import COCO

    gts, groups = truth(rows, names)
    rng = random.Random(1)
    common = ("cat", "dog", "car", "person", "chair", "bottle", "bicycle", "horse", "boat", "bird")
    items = []
    for r in rows:
        here = {target(names[b["label"]]) for b in r["boxes"]}
        present = sorted(t for t in here if t in COCO and r["id"] in gts.get(t, {})
                         and r["id"] not in groups.get(t, {}))
        if not present:
            continue
        word = rng.choice(present)
        noun = "people" if word == "person" else word + "s"
        absent = rng.choice([c for c in common if c not in here])
        items += [
            {"id": r["id"], "kind": "presence", "q": f"Is there a {word}?", "gold": "yes"},
            {"id": r["id"], "kind": "count", "q": f"How many {noun} are there?",
             "gold": len(gts[word][r["id"]])},
            {"id": r["id"], "kind": "absent", "q": f"Is there a {absent}?", "gold": "none"},
        ]
    return items


def grade(kind: str, gold, res: dict) -> str:
    """right, wrong, abstain, or unread (an answer that states neither yes nor a count)."""
    if res["abstained"]:
        return "right" if kind == "absent" else "abstain"
    text = res["answer"]
    said = re.match(r"I count (\d+)", text)
    if kind == "count":
        return ("right" if int(said[1]) == gold else "wrong") if said else "unread"
    if text.startswith("Yes"):
        return "right" if kind == "presence" else "wrong"
    return "unread"


def cmd_gate(a) -> None:
    """The product path (analyze_image) on held-out photos with D-FINE off, then on."""
    from organ.visual_organ import analyze_image

    rows, names = records("heldout", a.n)
    items = gate_items(rows, names)
    out = {}
    for label, flag in (("off", "0"), ("on", "1")):
        os.environ["REBAR_DETECT"] = flag
        tally: dict = {}
        answers = []
        for it in items:
            res = analyze_image(str(DATA / "images" / f"{it['id']}.jpg"), question=it["q"])
            g = grade(it["kind"], it["gold"], res)
            tally.setdefault(it["kind"], {}).setdefault(g, 0)
            tally[it["kind"]][g] += 1
            answers.append({**it, "grade": g, "reason": res["reason"],
                            "words": res["ocr"].get("word_count"), "answer": res["answer"][:200]})
        out[label] = {"tally": tally, "answers": answers}
        print(label, len(items), "questions", json.dumps(tally), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def _status(key: str) -> float:
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    return float("nan")


def cmd_latency(a) -> None:
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(a.threads)
    import torch

    torch.set_num_threads(a.threads)
    from model import detect as det

    rows, names = records("heldout", a.n)
    out = {"model": a.model, "threads": a.threads, "images": len(rows),
           "rss_mb_torch_imported": round(_status("VmRSS"))}
    import transformers  # noqa: F401
    from transformers import (AutoImageProcessor, DFineForObjectDetection,  # noqa: F401
                              Owlv2ForObjectDetection, Owlv2Processor)

    out["rss_mb_libraries_imported"] = round(_status("VmRSS"))
    t0 = time.time()
    det._load_dfine() if a.model == "dfine" else det._load_owl(a.model == "owl-int8")
    out["load_s"] = round(time.time() - t0, 1)
    out["rss_mb_loaded"] = round(_status("VmRSS"))
    wall, cpu = [], []
    for r in rows:
        pil = det.open_image(DATA / "images" / f"{r['id']}.jpg")
        t0, c0 = time.perf_counter(), time.process_time()
        run_model(a.model, pil, ["kitten", "wheel", "window"], 0.3)
        wall.append(time.perf_counter() - t0)
        cpu.append(time.process_time() - c0)
    out["wall_s_median"] = round(float(np.median(wall)), 2)
    out["wall_s_min"] = round(min(wall), 2)
    out["cpu_s_median"] = round(float(np.median(cpu)), 2)
    out["peak_rss_mb"] = round(_status("VmHWM"))
    out["load_average"] = os.getloadavg()[0]
    print(json.dumps(out))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    models = ["dfine", "owl-int8", "owl-fp32"]
    d = sub.add_parser("detect")
    d.add_argument("model", choices=models)
    d.add_argument("--split", default="heldout")
    d.add_argument("--n", type=int, default=200)
    d.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("file")
    s.add_argument("--threshold", type=float)
    s.add_argument("--sweep", action="store_true")
    g = sub.add_parser("gate")
    g.add_argument("--n", type=int, default=100)
    g.add_argument("--out", required=True)
    lat = sub.add_parser("latency")
    lat.add_argument("model", choices=models)
    lat.add_argument("--threads", type=int, default=4)
    lat.add_argument("--n", type=int, default=10)
    a = p.parse_args()
    {"detect": cmd_detect, "score": cmd_score, "gate": cmd_gate, "latency": cmd_latency}[a.cmd](a)


if __name__ == "__main__":
    main()
