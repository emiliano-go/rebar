#!/usr/bin/env python3
"""Group FUNSD word boxes into text lines and export line crops + gold text."""
import io, json, os, sys
import pyarrow.parquet as pq
from PIL import Image

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "train"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT = sys.argv[3] if len(sys.argv) > 3 else "funsd_lines"
DATA_ROOT = os.environ.get("REBAR_MULTIBENCH_DATA", "/data/agent-work/tmp/multibench-data")
PQ = f"{DATA_ROOT}/funsd/data/{SPLIT}-00000-of-00001.parquet"

def group_lines(words, boxes):
    rows = sorted(zip(boxes, words), key=lambda wb: (wb[0][1], wb[0][0]))
    lines = []
    for box, word in rows:
        x0, y0, x1, y1 = box
        cy = (y0 + y1) / 2
        h = max(1, y1 - y0)
        placed = False
        for ln in lines:
            ly0 = min(b[1] for b in ln["boxes"]); ly1 = max(b[3] for b in ln["boxes"])
            lcy = (ly0 + ly1) / 2
            lh = max(1, ly1 - ly0)
            if abs(cy - lcy) <= 0.5 * min(h, lh):
                ln["boxes"].append(box); ln["words"].append(word); placed = True; break
        if not placed:
            lines.append({"boxes": [box], "words": [word]})
    for ln in lines:
        ln["bbox"] = [min(b[0] for b in ln["boxes"]), min(b[1] for b in ln["boxes"]),
                      max(b[2] for b in ln["boxes"]), max(b[3] for b in ln["boxes"])]
        ln["text"] = " ".join(ln["words"])
        del ln["boxes"], ln["words"]
    lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    return lines

table = pq.read_table(PQ).slice(0, LIMIT).to_pylist()
os.makedirs(OUT, exist_ok=True)
manifest = []
for page in table:
    img = Image.open(io.BytesIO(page["image"]["bytes"])).convert("L")
    lines = group_lines(page["words"], page["bboxes"])
    for li, ln in enumerate(lines):
        x0, y0, x1, y1 = ln["bbox"]
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        pad = 4
        left = max(0, min(img.width - 1, x0 - pad))
        top = max(0, min(img.height - 1, y0 - pad))
        right = max(left + 1, min(img.width, x1 + pad))
        bottom = max(top + 1, min(img.height, y1 + pad))
        crop = img.crop((left, top, right, bottom))
        name = f"p{page['id']}_l{li:03d}.png"
        crop.save(os.path.join(OUT, name))
        manifest.append({"image": os.path.join(OUT, name), "gold": ln["text"], "page": page["id"], "line": li})
with open(os.path.join(OUT, "manifest.jsonl"), "w") as fh:
    for m in manifest:
        fh.write(json.dumps(m) + "\n")
print(f"wrote {len(manifest)} lines to {OUT}/manifest.jsonl")
