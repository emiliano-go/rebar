"""Printed/handwritten math formula recognition with TexTeller (OleehyO/TexTeller,
Apache-2.0, ViT encoder + trocr-style decoder, torch weights). CPU only.

evaluate(): renders each reference formula with pdflatex, recognises the PNG with
TexTeller, and scores exact match (whitespace-insensitive) and character error
rate. Each prediction is also compile-checked as a display-math block: a formula
that does not compile is counted as a failure, not silently accepted."""
from __future__ import annotations

import os
import re
import subprocess

from PIL import Image

from .compile import compile_tex
from .metrics import cer

MODEL_DIR = "/data/agent-work/latex/models/texteller"


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def strip_delims(s: str) -> str:
    s = s.strip()
    for a, b in (("\\[", "\\]"), ("$$", "$$"), ("$", "$"), ("\\(", "\\)")):
        if s.startswith(a) and s.endswith(b) and len(s) >= len(a) + len(b):
            return s[len(a):len(s) - len(b)].strip()
    return s


def canon(s: str) -> str:
    """Brace canonicalisation applied to both sides for the normalised exact match:
    x^{2} and x^2 are the same formula; \\frac{a}{b} is kept as written."""
    s = _squash(s)
    return re.sub(r"([\^_])\{([A-Za-z0-9])\}", r"\1\2", s)


def render_formula(tex: str, out_png: str, workdir: str) -> bool:
    doc = (r"\documentclass[preview,border=6pt]{standalone}"
           r"\usepackage{amsmath,amssymb,amsfonts}\begin{document}$\displaystyle " + tex + r"$\end{document}")
    os.makedirs(workdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(out_png))[0]
    with open(os.path.join(workdir, name + ".tex"), "w", encoding="utf-8") as f:
        f.write(doc)
    p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"],
                       cwd=workdir, capture_output=True, text=True, timeout=120)
    pdf = os.path.join(workdir, name + ".pdf")
    if p.returncode != 0 or not os.path.exists(pdf):
        return False
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", pdf, out_png[:-4]], check=True)
    return True


def preprocess(im, size: int = 448, mean: float = 0.9, std: float = 0.1):
    """Grayscale, pad to square on white, resize to size x size, normalise.
    TexTeller's repo ships no preprocessor config, so size comes from config.json
    (encoder.image_size=448, num_channels=1); mean/std are a chosen setting."""
    import torch
    g = im.convert("L")
    w, h = g.size
    side = max(w, h)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(g, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.BILINEAR)
    x = torch.tensor(list(canvas.getdata()), dtype=torch.float32).view(1, 1, size, size) / 255.0
    return (x - mean) / std


class TexTellerOCR:
    def __init__(self, model_dir: str = MODEL_DIR, mean: float = 0.9, std: float = 0.1):
        self.mean, self.std = mean, std
        import torch
        from transformers import PreTrainedTokenizerFast, VisionEncoderDecoderModel
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        self.torch = torch
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir).eval()
        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(model_dir, "tokenizer.json"))
        self.tok = tok

    def recognize(self, images, max_new_tokens: int = 200):
        out = []
        for im in images:
            px = preprocess(im, mean=self.mean, std=self.std)
            with self.torch.no_grad():
                ids = self.model.generate(px, max_new_tokens=max_new_tokens, num_beams=1)
            out.append(self.tok.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return out


def evaluate(formulas, workdir: str, model: TexTellerOCR) -> dict:
    pngs, kept = [], []
    for i, f in enumerate(formulas):
        png = os.path.join(workdir, "m%03d.png" % i)
        if render_formula(f, png, workdir):
            pngs.append(png); kept.append(f)
    preds = model.recognize([Image.open(p) for p in pngs])
    rows, exact, compiled, cers, canon_exact = [], 0, 0, [], []
    for ref, hyp0 in zip(kept, preds):
        hyp = strip_delims(hyp0)
        em = _squash(ref) == _squash(hyp)
        emc = canon(ref) == canon(hyp)
        canon_exact.append(emc)
        exact += em
        c = cer(ref, hyp)
        cers.append(c)
        comp = compile_tex(
            "\\documentclass{article}\\usepackage{amsmath,amssymb}\\begin{document}\\[\n" + hyp
            + "\n\\]\\end{document}\n", os.path.join(workdir, "chk"), "chk").ok
        compiled += comp
        rows.append({"ref": ref, "hyp": hyp, "exact": em, "canon_exact": emc,
                     "cer": round(c, 3), "compiles": comp})
    n = len(kept)
    return {"n": n, "rendered": n, "exact_match": round(exact / n, 3),
            "canon_exact_match": round(sum(canon_exact) / n, 3),
            "mean_cer": round(sum(cers) / n, 4), "compile_rate": round(compiled / n, 3), "rows": rows}
