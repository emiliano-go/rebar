"""Reader heads for the reasoner: statement -> facts (extract) and question -> goals (plan).

    from model.reader_heads import load
    heads = load()
    heads.extract("Ana's birthday is 12 April 1990.")
    heads.plan("how old is Ana?")
    evidence_value(item)  # the dict to store as a reasoner fact, precision included

Both heads are trained by training/reasoner/train_extract.py and train_plan.py on synthetic data
(see training/reasoner/manifest.json) and saved under models/reasoner_heads/. Each returns
nothing below its calibrated threshold (calibration_*.json, chosen on unseen-word held-out data).

extract(sentence) -> list of dicts with keys entity, attribute, value, unit, vtype, precision,
    confidence. vtype is one of "number", "date", "text", "bool" (the reasoner's fact types).
    For vtype "date", precision is "day" (value ISO YYYY-MM-DD), "month" (YYYY-MM) or "year"
    (YYYY). Every precision is kept: the reasoner answers at the precision it was given.
    A statement about the speaker ("my salary is ...") has entity "user".

evidence_value(item) -> the value dict to store as a reasoner fact (entity, attribute, value,
    vtype, unit, and precision for dates).

plan(question) -> list of organ.internal.reasoner.Want, or None when the question is not a
    derivation. Mapping: lookup -> direct; home -> direct on "home city" (assumed attribute);
    age -> age (birth attribute defaults to birth_date); since/until -> date_diff with the
    other side set to the reasoner's TODAY_REF (the injected today); count -> count over the
    entity's stored facts for the attribute (the answer states what it counted, and is not a
    completeness claim).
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
from organ.internal.reasoner import TODAY_REF, Want  # noqa: E402

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
MODELS = ROOT / "models" / "reasoner_heads"
ASSUMED_HOME_ATTRIBUTE = "home city"
ASSUMED_BIRTH_ATTRIBUTE = "birth_date"
CLOCK = TODAY_REF

_VTYPE_OF = {"date_day": ("date", "day"), "date_month": ("date", "month"),
             "date_year": ("date", "year"), "number": ("number", None),
             "text": ("text", None), "bool": ("bool", None)}


@dataclass
class ReaderHeads:
    encoder: common.SharedEncoder  # frozen, shared by both organelles
    extractor: common.WordHead
    planner: common.WordHead
    tokenizer: object
    extract_threshold: float
    plan_threshold: float
    device: torch.device

    def extract(self, sentence: str) -> list[dict]:
        words = TOKEN_RE.findall(sentence)
        if not words:
            return []
        tags, types = common.predict(self.extractor, self.encoder, self.tokenizer,
                                     [{"words": words}], self.device)[0]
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
        tags, _ = common.predict(self.planner, self.encoder, self.tokenizer,
                                 [{"words": words}], self.device)[0]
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
            elif kind == "count" and attr:
                wants.append(Want(goal_id=gid, entity=ent, attribute=attr, rule="count"))
        return wants or None


def evidence_value(item: dict) -> dict:
    """The reasoner fact value for one extract() item. Dates keep their precision."""
    out = {"entity": item["entity"], "attribute": item["attribute"], "value": item["value"],
           "vtype": item["vtype"], "unit": item["unit"] or ""}
    if item["vtype"] == "date":
        out["precision"] = item["precision"]
    return out


def load(models_dir: Path | None = None, device: str = "cpu") -> ReaderHeads:
    """Loads both heads over one shared encoder. Raises if a head file or the encoder is missing.

    The encoder is the process-wide instance from common.shared_encoder: the frozen base
    encoder, or the fine-tuned one when the directory holds encoder.pt. Each head file names
    the encoder it was trained on, and a mismatch is refused.
    """
    base = Path(models_dir) if models_dir else MODELS / "joint"
    dev = torch.device(device)
    layers = None
    for name in ("extractor", "planner"):
        ck_layers = tuple(torch.load(base / f"{name}_head.pt", map_location="cpu",
                                     weights_only=False).get("layers", [-1]))
        if layers is not None and ck_layers != layers:
            raise ValueError("both heads must read the same encoder layers")
        layers = ck_layers
    # a directory with encoder.pt holds a jointly fine-tuned encoder (train_joint.py);
    # otherwise the frozen base encoder from the HF cache is used
    weights = base / "encoder.pt"
    encoder = common.shared_encoder(device, layers=layers,
                                    weights=str(weights) if weights.exists() else None)
    tokenizer = AutoTokenizer.from_pretrained(common.ENCODER, local_files_only=True)
    heads = {}
    for name in ("extractor", "planner"):
        ck = torch.load(base / f"{name}_head.pt", map_location=dev, weights_only=False)
        if ck["encoder"] != encoder.name:
            raise ValueError(f"{name} head was trained on {ck['encoder']}, not {encoder.name}")
        head = common.WordHead(encoder.feature_dim, len(ck["tags"]),
                               len(ck.get("value_types", [])),
                               width=ck["width"], context=ck.get("context", "mlp"))
        head.load_state_dict(ck["state_dict"])
        heads[name] = head.to(dev).eval()
    ex_cal = json.loads((base / "extractor_calibration.json").read_text())
    pl_cal = json.loads((base / "planner_calibration.json").read_text())
    return ReaderHeads(encoder, heads["extractor"], heads["planner"], tokenizer,
                       float(ex_cal["threshold"]), float(pl_cal["threshold"]), dev)
