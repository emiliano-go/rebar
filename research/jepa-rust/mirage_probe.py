"""Mirage as an image organ: OCR and constrained decisions on Rebar-like text.

Protocol (fixed before the formal rerun; smoke tests preceded it):
- 10 clean canonical Rebar prompts, rendered as a plain document line
  (1100x180, 34 px, 80 px margins, white background, black Adwaita Sans).
- OCR metric: Mirage's `text` section, ordered left-to-right, exact duplicates
  removed; exact string match and character error rate (CER) against the
  rendered ground truth.
- Text-interface metric: the OCR string goes through
  `organ.canonical_verify.verify`; exact match of the final command.
- Decision metric: a form with one ordered-choice field over the six Rebar
  tool families; exact match against the family of the rendered prompt.
- Latency: wall ms per call on this CPU host, reported with the host load.
- Adoption rule: adopt only if OCR+verify exact >= 0.65 or decision exact
  >= 0.65, and CPU latency is inside Rebar's 350 ms/image budget.

Run with the shared ephemeral Cactus venv (no new install):
  PYTHONPATH=/data/agent-work/wt-image-support \
  /data/agent-work/tmp/cactus-test/venv/bin/python \
    research/jepa-rust/mirage_probe.py
"""
import json
import os
import sys
import time

import cactus
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REBAR)
sys.path.insert(0, os.path.join(REBAR, "model"))

from organ.canonical_verify import verify  # noqa: E402

MAPPING = [
    ("airplane", "schedule a meeting with Sara on Friday at 10:00", "meetings"),
    ("automobile", "add car wax to my shopping list", "shopping"),
    ("bird", "what is on my shopping list", "shopping"),
    ("cat", "log my insulin dose at noon", "meds"),
    ("deer", "i spent 40 dollars on diesel", "expenses"),
    ("dog", "add a book called The Art of Racing to my reading list", "books"),
    ("frog", "remember that my wifi password is green", "facts"),
    ("horse", "what meetings do i have on Monday", "meetings"),
    ("ship", "how much did i spend this week", "expenses"),
    ("truck", "mark my bicycle as bought", "shopping"),
]

FAMILIES = ["shopping", "meetings", "expenses", "meds", "books", "facts"]
FONT = "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf"
OUT = os.environ.get("MIRAGE_OUT", "/data/agent-work/tmp/cactus-mirage/work")
TEMPLATES = os.path.join(HERE, "templates_text_interface.json")


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def render(text, path):
    img = Image.new("RGB", (1100, 180), "white")
    d = ImageDraw.Draw(img)
    d.text((80, 65), text, font=ImageFont.truetype(FONT, 34), fill="black")
    img.save(path)


def ocr_text(record):
    items = sorted(record.get("text", []),
                   key=lambda x: (x["bbox"][0] + x["bbox"][2]) / 2)
    seen = []
    for item in items:
        s = item.get("string", "").strip()
        if s and s not in seen:
            seen.append(s)
    return " ".join(seen)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(TEMPLATES) as fh:
        templates = json.load(fh)
    cactus.set_threads(int(os.environ.get("CACTUS_THREADS", "16")))
    m = cactus.Mirage()
    rows = []
    for i, (name, text, family) in enumerate(MAPPING):
        path = os.path.join(OUT, f"plain-{i:02d}.png")
        render(text, path)
        t0 = time.time()
        rec = m.describe(path, options={"sections": ["text"]})
        ocr_ms = 1000 * (time.time() - t0)
        ocr = ocr_text(rec)
        final, vrec = verify(ocr, "", templates)
        t0 = time.time()
        form = {"tool": {"enum": FAMILIES}}
        decision = m.extract(path, form)["form"]["tool"]
        dec_ms = 1000 * (time.time() - t0)
        rows.append(dict(
            i=i, name=name, family=family, truth=text, ocr=ocr,
            ocr_exact=ocr == text,
            cer=round(lev(ocr, text) / max(len(text), 1), 4),
            final=final, final_exact=final == text, mode=vrec["mode"],
            decision=decision.get("value"),
            decision_exact=decision.get("value") == family,
            decision_prob=decision.get("probability"),
            ocr_ms=round(ocr_ms, 1), decision_ms=round(dec_ms, 1)))
        print(json.dumps({k: rows[-1][k] for k in
                          ("i", "name", "ocr_exact", "cer", "final_exact",
                           "decision", "decision_exact", "ocr_ms",
                           "decision_ms")}))
    summary = {
        "n": len(rows),
        "ocr_exact": sum(r["ocr_exact"] for r in rows) / len(rows),
        "final_exact": sum(r["final_exact"] for r in rows) / len(rows),
        "mean_cer": round(sum(r["cer"] for r in rows) / len(rows), 4),
        "decision_exact": sum(r["decision_exact"] for r in rows) / len(rows),
        "ocr_ms_min": min(r["ocr_ms"] for r in rows),
        "ocr_ms_max": max(r["ocr_ms"] for r in rows),
        "ocr_ms_mean": round(sum(r["ocr_ms"] for r in rows) / len(rows), 1),
        "decision_ms_mean": round(
            sum(r["decision_ms"] for r in rows) / len(rows), 1),
        "rows": rows,
    }
    print(json.dumps({k: summary[k] for k in summary if k != "rows"},
                     indent=1))
    with open(os.path.join(OUT, "mirage_results.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
