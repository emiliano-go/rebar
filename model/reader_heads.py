"""Reader heads for the reasoner: statement -> facts (extract) and question -> goals (plan).

    from model.reader_heads import load
    heads = load()
    heads.extract("Ana's birthday is 12 April 1990.")
    heads.plan("how old is Ana?")

Both heads are trained by training/reasoner/train_extract.py and train_plan.py on synthetic data
(see training/reasoner/manifest.json) and saved under models/reasoner_heads/. Each returns
nothing below its calibrated threshold (calibration_*.json, chosen on unseen-word held-out data).

extract(sentence) -> list of dicts with keys entity, attribute, value, unit, vtype, precision,
    confidence. vtype is one of "number", "date", "text", "bool" (the reasoner's fact types).
    For vtype "date", precision is "day" (value ISO YYYY-MM-DD), "month" (YYYY-MM) or "year"
    (YYYY). The reasoner's fact check accepts only day precision, so callers should store
    only precision == "day" dates.

plan(question) -> list of organ.internal.reasoner.Want, or None when the question is not a
    derivation. Mapping: lookup -> direct; home -> direct on "home city" (assumed attribute);
    age -> age (birth attribute defaults to birth_date); since/until -> date_diff with the
    other side set to "today" (assumed; the reasoner's clock handling is not verified here);
    count goals are dropped: the reasoner's count rule needs a scalar value and complete/basis,
    which a question does not state.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "reasoner"))
sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import train_extract as _ex  # noqa: E402
import train_plan as _pl  # noqa: E402
from organ.internal.reasoner import Want  # noqa: E402

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
MODELS = ROOT / "models" / "reasoner_heads"
ASSUMED_HOME_ATTRIBUTE = "home city"
ASSUMED_BIRTH_ATTRIBUTE = "birth_date"
CLOCK = "today"

_VTYPE_OF = {"date_day": ("date", "day"), "date_month": ("date", "month"),
             "date_year": ("date", "year"), "number": ("number", None),
             "text": ("text", None), "bool": ("bool", None)}


@dataclass
class ReaderHeads:
    extractor: common.Tagger
    planner: common.Tagger
    tokenizer: object
    extract_threshold: float
    plan_threshold: float
    device: torch.device

    def extract(self, sentence: str) -> list[dict]:
        words = TOKEN_RE.findall(sentence)
        if not words:
            return []
        tags, types = common.predict(self.extractor, self.tokenizer, [{"words": words}],
                                     self.device)[0]
        facts = _ex.decode(words, tags, types)
        out = []
        for f in facts:
            if not f["parsed"] or f["conf"] < self.extract_threshold:
                continue
            vtype, precision = _VTYPE_OF[f["vtype"]]
            value = f["value"]
            if vtype == "number":
                value = float(value) if "." in value else int(value)
            elif vtype == "bool":
                value = value == "true"
            out.append({"entity": f["entity"], "attribute": f["attribute"], "value": value,
                        "unit": f["unit"], "vtype": vtype, "precision": precision,
                        "confidence": round(f["conf"], 4)})
        return out

    def plan(self, question: str) -> list[Want] | None:
        words = TOKEN_RE.findall(question)
        if not words:
            return None
        tags, _ = common.predict(self.planner, self.tokenizer, [{"words": words}],
                                 self.device)[0]
        goals = _pl.decode(words, tags, self.plan_threshold)
        wants: list[Want] = []
        for i, g in enumerate(goals):
            gid = f"g{i}"
            ent, attr, kind = g["entity"], g["attribute"], g["kind"]
            if not ent:
                continue
            if kind == "lookup" and attr:
                wants.append(Want(goal_id=gid, entity=ent, attribute=attr, rule="direct"))
            elif kind == "home":
                wants.append(Want(goal_id=gid, entity=ent, attribute=ASSUMED_HOME_ATTRIBUTE,
                                  rule="direct"))
            elif kind == "age":
                wants.append(Want(goal_id=gid, entity=ent, attribute=ASSUMED_BIRTH_ATTRIBUTE,
                                  rule="age", params={}))
            elif kind == "since" and attr:
                wants.append(Want(goal_id=gid, entity=ent, attribute=attr, rule="date_diff",
                                  params={"start": attr, "end": CLOCK}))
            elif kind == "until" and attr:
                wants.append(Want(goal_id=gid, entity=ent, attribute=attr, rule="date_diff",
                                  params={"start": CLOCK, "end": attr}))
            # count goals are not emitted: the reasoner's count rule needs a scalar value
            # and complete/basis, which a question does not state
        return wants or None


def load(models_dir: Path | None = None, device: str = "cpu") -> ReaderHeads:
    """Loads both heads. Raises if a weight file or the encoder is missing."""
    base = Path(models_dir) if models_dir else MODELS
    dev = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(common.ENCODER, local_files_only=True)
    ex_ck = torch.load(base / "extractor.pt", map_location=dev, weights_only=False)
    ex = common.Tagger(len(ex_ck["tags"]), len(ex_ck["value_types"]))
    ex.load_state_dict(ex_ck["state_dict"])
    ex.to(dev).eval()
    pl_ck = torch.load(base / "planner.pt", map_location=dev, weights_only=False)
    pl = common.Tagger(len(pl_ck["tags"]), 0)
    pl.load_state_dict(pl_ck["state_dict"])
    pl.to(dev).eval()
    ex_cal = json.loads((base / "extractor_calibration.json").read_text())
    pl_cal = json.loads((base / "planner_calibration.json").read_text())
    return ReaderHeads(ex, pl, tokenizer, float(ex_cal["threshold"]),
                       float(pl_cal["threshold"]), dev)
