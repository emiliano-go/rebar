"""Reader heads for the reasoner: statement -> facts (extract) and question -> goals (plan).

    from model.reader_heads import load
    heads = load()
    heads.extract("Ana's birthday is 12 April 1990.")
    heads.plan("how old is Ana?")

Both heads are trained by training/reasoner/ on synthetic data and share one e5 encoder, which
runs on the Rust encoder; the small recurrent layers on top are plain numpy. Each returns
nothing below its calibrated threshold. No torch.

extract(sentence) -> dicts with entity, attribute, value, unit, vtype, precision, confidence.
    vtype is "number", "date", "text" or "bool". A date's precision is "day", "month" or
    "year". A statement about the speaker ("my salary is ...") has entity "user".

plan(question) -> list of organ.internal.reasoner.Want, or None when nothing is asked of the
    reasoner. lookup -> direct; home -> direct on "home city"; age -> age from birth_date;
    since/until -> date_diff against today; count -> count over the entity's stored facts.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from model.reasoner_text import decode_facts, decode_goals
from model.rust_encoder import MODELS, Encoder
from organ.internal.reasoner import TODAY_REF, Want

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
ASSUMED_HOME_ATTRIBUTE = "home city"
ASSUMED_BIRTH_ATTRIBUTE = "birth_date"
CLOCK = TODAY_REF
_erf = np.vectorize(math.erf, otypes=[np.float32])
_BIRTH_WORDS = frozenset({"birthday", "birth day", "date of birth", "birth date"})
_I_WAS_BORN = re.compile(r"\bI was born\b", re.IGNORECASE)
_MY_NAMED_BORN = re.compile(r"\b[Mm]y \w+ ([A-Z][a-z]+) was born\b")
_VTYPE_OF = {"date_day": ("date", "day"), "date_month": ("date", "month"),
             "date_year": ("date", "year"), "number": ("number", None),
             "text": ("text", None), "bool": ("bool", None)}


def _softmax(x: np.ndarray) -> np.ndarray:
    raised = np.exp(x - x.max(-1, keepdims=True))
    return raised / raised.sum(-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Head:
    """LayerNorm, linear, GELU, a residual two-way GRU over the words, then the outputs."""

    def __init__(self, weights: dict[str, np.ndarray], prefix: str) -> None:
        self.w = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}

    def _gru(self, x: np.ndarray, suffix: str) -> np.ndarray:
        w = self.w
        size = w["gru.weight_hh_l0" + suffix].shape[1]
        fed = x @ w["gru.weight_ih_l0" + suffix].T + w["gru.bias_ih_l0" + suffix]
        state, out = np.zeros(size, np.float32), np.empty((len(x), size), np.float32)
        weight, bias = w["gru.weight_hh_l0" + suffix], w["gru.bias_hh_l0" + suffix]
        for t, row in enumerate(fed):
            past = weight @ state + bias
            reset = _sigmoid(row[:size] + past[:size])
            keep = _sigmoid(row[size:2 * size] + past[size:2 * size])
            new = np.tanh(row[2 * size:] + reset * past[2 * size:])
            state = (1.0 - keep) * new + keep * state
            out[t] = state
        return out

    def __call__(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        w = self.w
        mean = features.mean(-1, keepdims=True)
        spread = np.sqrt(((features - mean) ** 2).mean(-1, keepdims=True) + 1e-5)
        z = (features - mean) / spread * w["body.0.weight"] + w["body.0.bias"]
        z = z @ w["body.2.weight"].T + w["body.2.bias"]
        z = 0.5 * z * (1.0 + _erf(z / math.sqrt(2.0)))
        z = z + np.concatenate(
            [self._gru(z, ""), self._gru(z[::-1], "_reverse")[::-1]], axis=1)
        typed = _softmax(z @ w["typ.weight"].T + w["typ.bias"]) if "typ.weight" in w else None
        return _softmax(z @ w["tag.weight"].T + w["tag.bias"]), typed


class ReaderHeads:
    def __init__(self, folder: Path) -> None:
        self.encoder = Encoder(folder, max_length=128)
        self.encoder.tokenizer.enable_truncation(128)
        meta = json.loads((folder / "reasoner.json").read_text())
        self.layers = tuple(meta["layers"])
        self.extract_threshold = float(meta["extract_threshold"])
        self.plan_threshold = float(meta["plan_threshold"])
        self.extractor = Head(self.encoder.head, "extractor.")
        self.planner = Head(self.encoder.head, "planner.")

    def _read(self, head: Head, words: list[str]):
        """Per word (tag chances, type chances), None where the sentence was cut off."""
        enc = self.encoder.tokenizer.encode(words, is_pretokenized=True)
        first: dict[int, int] = {}
        for at, word in enumerate(enc.word_ids):
            if word is not None:
                first.setdefault(word, at)
        states = self.encoder.hidden(enc.ids, enc.type_ids, self.layers)
        tags, types = head(states[[first[i] for i in sorted(first)]])
        missing = [None] * (len(words) - len(first))
        return (tags.tolist() + missing,
                None if types is None else types.tolist() + missing)

    def extract(self, sentence: str) -> list[dict]:
        words = TOKEN_RE.findall(sentence)
        if not words:
            return []
        out = []
        for f in decode_facts(words, *self._read(self.extractor, words)):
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
        return _named(sentence, out)

    def plan(self, question: str) -> list[Want] | None:
        words = TOKEN_RE.findall(question)
        if not words:
            return None
        goals = decode_goals(words, self._read(self.planner, words)[0], self.plan_threshold)
        wants: list[Want] = []
        for i, g in enumerate(goals):
            gid = f"g{i}"
            ent, attr, kind = g["entity"], g["attribute"], g["kind"]
            if not ent:
                continue
            if attr in _BIRTH_WORDS:
                attr = ASSUMED_BIRTH_ATTRIBUTE  # asked and stored under one name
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


def _named(sentence: str, facts: list[dict]) -> list[dict]:
    """One name per attribute: the reasoner's age rule reads "birth_date", and "moved to"
    said of both a place and a date is two attributes, not two values of one."""
    if whose := _MY_NAMED_BORN.search(sentence):  # "my dog Rex was born": Rex's, not mine
        for f in facts:
            if f["attribute"] == "born" and f["entity"] == "user":
                f["entity"], f["attribute"] = whose[1].lower(), ASSUMED_BIRTH_ATTRIBUTE
        facts = [f for f in facts if not (f["entity"] == "user" and f["value"] == whose[1].lower())]
    for f in facts:
        born = f["attribute"] == "born" and f["entity"] == "user" and _I_WAS_BORN.search(sentence)
        if f["vtype"] == "date" and (f["attribute"] in _BIRTH_WORDS or born):
            f["attribute"] = ASSUMED_BIRTH_ATTRIBUTE
    for f in facts:
        if f["vtype"] == "date" and any(
                g["vtype"] != "date" and (g["entity"], g["attribute"]) == (f["entity"], f["attribute"])
                for g in facts):
            place = next(g["value"] for g in facts if g["vtype"] != "date"
                         and (g["entity"], g["attribute"]) == (f["entity"], f["attribute"]))
            f["attribute"] += f" {place} date"  # two moves must not read as one, disagreeing
    return facts


def evidence_value(item: dict) -> dict:
    """The reasoner fact value for one extract() item. Dates keep their precision."""
    out = {"entity": item["entity"], "attribute": item["attribute"], "value": item["value"],
           "vtype": item["vtype"], "unit": item["unit"] or ""}
    if item["vtype"] == "date":
        out["precision"] = item["precision"]
    return out


def load(models_dir: Path | None = None) -> ReaderHeads:
    """The exported heads (training/reasoner/train.py replaces them). A missing export is an error."""
    return ReaderHeads(Path(models_dir) if models_dir else MODELS / "reasoner")
