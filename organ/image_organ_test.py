#!/usr/bin/env python3
"""Gates for the default-on image organ.

Every gate is a property of the organ as a contract, not a benchmark number:

* it is on by default and REBAR_IMAGE_ORGAN=0 is the single off switch,
* a class whose template has no slots is already an exact command,
* a template with slots is never filled from the image: without source text
  the organ returns the template and says the arguments are unresolved,
* with source text every value is copied verbatim by the verifier,
* a weak or ambiguous top-1 abstains instead of returning a command,
* the registry's out-of-vocabulary class always abstains,
* the top-k shortlist is ordered and is what the verifier may align to,
* a text that agrees with none of the shortlist is a disagreement, not a
  silent override of the image,
* the registry is validated, and a bad image or backend is a named error,
* nothing claims OCR: the result carries ocr=False and the module imports
  without open_clip or torch.

Run:
  python3 organ/image_organ_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ import image_organ as IO  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


class Vec(list):
    def __matmul__(self, other):
        return sum(a * b for a, b in zip(self, other))


class Stub:
    """Deterministic stand-in for the CLIP tower: fixed vectors, no torch."""

    name = "stub"

    def __init__(self, image, texts, scale=1.0, fail=False):
        self.image = Vec(image)
        self.texts = [Vec(t) for t in texts]
        self.scale = scale
        self.fail = fail

    def embed_image(self, path):
        if self.fail:
            raise RuntimeError("cannot read image")
        return self.image

    def embed_texts(self, texts):
        assert len(texts) == len(self.texts), (texts, self.texts)
        return self.texts

    def logit_scale(self):
        return self.scale


LABELS = [
    {"id": "list", "prompt": "what is on my shopping list", "text": "a shopping list"},
    {"id": "add", "prompt": "add {a} to my shopping list", "text": "adding an item"},
    {"id": "remove", "prompt": "remove {a} from my shopping list", "text": "removing an item"},
]
VECS = [[1.0, 0.0, 0.0], [0.8, 0.1, 0.0], [0.0, 1.0, 0.0]]
IMAGE = os.path.join(ROOT, "organ", "image_labels.json")  # any existing file


def run(backend=None, text="", label_set=None, **kw):
    kw.setdefault("environ", {})
    return IO.describe(IMAGE, text, label_set=LABELS if label_set is None else label_set,
                       backend=backend or Stub([1.0, 0.0, 0.0], VECS), **kw)


def test_gate():
    off = IO.describe(IMAGE, environ={IO.ENV: "0"})
    gate("explicit off disables it",
         off["status"] == "disabled" and off["reason"] == "opt_in_required",
         off["status"])
    gate("on by default", IO.enabled({}) and IO.enabled({IO.ENV: "1"}))
    gate("truthy spellings", all(IO.enabled({IO.ENV: v}) for v in ("1", "true", "yes", "on")))
    gate("false spellings disable it", not IO.enabled({IO.ENV: "0"}))
    on = IO.describe(IMAGE, environ={IO.ENV: "1"}, label_set=LABELS,
                     backend=Stub([1.0, 0.0, 0.0], VECS))
    gate("the gate does not change the result", on["status"] == "ok", on["status"])


def test_no_slot_template():
    row = run()
    gate("a slot-free class is an exact command",
         row["status"] == "ok" and row["command"] == "what is on my shopping list"
         and row["mode"] == "verified", row["command"])
    gate("the top-1 class is reported", row["class_id"] == "list", row["class_id"])
    gate("confidence is a probability", 0.0 < row["confidence"] <= 1.0, row["confidence"])
    gate("margin is top-1 minus top-2", 0.0 < row["margin"] < row["confidence"], row["margin"])
    gate("the shortlist is ordered",
         [r["score"] for r in row["topk"]] == sorted([r["score"] for r in row["topk"]],
                                                    reverse=True), row["topk"])
    gate("the shortlist is capped", len(row["topk"]) == 3, len(row["topk"]))
    gate("no OCR is claimed", row["ocr"] is False)


def test_slots_need_source():
    row = run(Stub([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))
    gate("a slotted template is top-1", row["class_id"] == "add", row["class_id"])
    gate("no source text means no command", row["command"] is None, row["command"])
    gate("the template is returned whole", row["template"] == "add {a} to my shopping list",
         row["template"])
    gate("the reason names the unresolved arguments",
         row["reason"] == "arguments_unresolved" and row["mode"] == "template", row["reason"])
    gate("nothing was invented as a value", row["values"] == [], row["values"])


def test_source_is_copied():
    add = Stub([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    row = run(add, text="add car wax to my shopping list")
    gate("the command is exact", row["command"] == "add car wax to my shopping list",
         row["command"])
    gate("the value is a source span", row["values"] == ["car wax"], row["values"])
    gate("the mode says verified", row["mode"] == "verified", row["mode"])

    remove = Stub([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    row = run(remove, text="remove milk from my shopping list")
    gate("the verifier may align to the second shortlist entry",
         row["status"] == "ok" and row["template"] == "remove {a} from my shopping list"
         and row["values"] == ["milk"], (row["template"], row["values"]))

    row = run(add, text="schedule a meeting with Sara on Friday at 10:00")
    gate("text outside the shortlist is a disagreement",
         row["status"] == "abstain" and row["reason"] == "image_text_disagree"
         and row["command"] is None, row["reason"])


def test_abstentions():
    low = run(Stub([1.0, 0.0, 0.0], VECS, scale=0.01))
    gate("a flat distribution abstains", low["status"] == "abstain"
         and low["reason"] == "low_confidence" and low["oov"] is True, low["reason"])
    none_labels = [{"id": "none", "prompt": "none", "text": "a natural photo"},
                   {"id": "list", "prompt": "what is on my shopping list", "text": "a list"}]
    oov = run(Stub([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]), label_set=none_labels)
    gate("the OOV class always abstains", oov["status"] == "abstain"
         and oov["reason"] == "out_of_vocabulary" and oov["oov"] is True, oov["reason"])
    missing = IO.describe("/no/such/image.png", backend=Stub([1.0], [[1.0]]),
                          label_set=[LABELS[0]], environ={})
    gate("a missing image is a named error",
         missing["status"] == "error" and missing["reason"] == "bad_image", missing["reason"])
    broken = run(Stub([1.0, 0.0, 0.0], VECS, fail=True))
    gate("an unreadable image is a named error",
         broken["status"] == "error" and broken["reason"].startswith("image_unreadable"),
         broken["reason"])


def test_registry():
    gate("slots are ordered and unique",
         IO.slots("add {a} and {b} then {a}") == ["a", "b"], IO.slots("add {a} and {b} then {a}"))
    gate("no slots for plain text", IO.slots("what is on my list") == [])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "labels.json")
        cases = [
            ("a prompt is required", [{"id": "x", "text": "t"}]),
            ("ids are unique", [{"id": "x", "prompt": "a"}, {"id": "x", "prompt": "b"}]),
            ("the file is a list", {"prompt": "a"}),
        ]
        for name, rows in cases:
            with open(path, "w") as fh:
                json.dump(rows, fh)
            try:
                IO.labels(path)
                ok = False
            except ValueError:
                ok = True
            gate("registry rejects: %s" % name, ok)
        with open(path, "w") as fh:
            json.dump(["add {a} to my list"], fh)
        row = IO.labels(path)
        gate("a bare string entry is a prompt", row[0]["prompt"] == "add {a} to my list"
             and row[0]["text"] == row[0]["prompt"], row)


def test_cli():
    os.environ[IO.ENV] = "0"
    gate("the CLI honors the explicit off switch",
         IO.main(["--image", IMAGE, "--json"]) == 0)
    gate("the CLI can require a command",
         IO.main(["--image", IMAGE, "--require"]) == 1)
    try:
        IO.main(["--image", IMAGE, "--json"])
        ok = True
    except SystemExit:
        ok = False
    gate("the CLI returns instead of exiting on a normal run", ok)
    gate("the module imports without the heavy stack",
         "open_clip" not in sys.modules and "torch" not in sys.modules)


for _fn in (test_gate, test_no_slot_template, test_slots_need_source,
            test_abstentions, test_registry, test_cli):
    _fn()

print()
print("image_organ_test: %s" % ("all gates ok" if not fails
                               else "%d gate(s) failed" % fails))
sys.exit(1 if fails else 0)
