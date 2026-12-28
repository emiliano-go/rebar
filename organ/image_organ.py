"""Opt-in image organ: an image becomes a canonical command, or an abstention.

The organ is **on by default**. ``REBAR_IMAGE_ORGAN=0`` turns it off; a missing
vision tower or unreadable image degrades to an explicit abstention, never a
fabricated command.

One image goes through three stages:

1. **Classify.** A frozen CLIP image tower is compared with one caption per
   entry of a label registry (``organ/image_labels.json`` by default). The
   registry entry carries the canonical Rebar template that class stands for.
2. **Gate.** The top-1 class must clear a probability and a margin floor and
   must not be the registry's out-of-vocabulary class. Otherwise the organ
   abstains and says why; it never returns a guess as if it were a command.
3. **Verify.** A template with no slots is already an exact command. A
   template with slots is filled only by :func:`organ.canonical_verify.verify`
   from text the caller supplied: every value is copied verbatim from that
   source. With no source text, the template is returned with its slots
   unresolved and the organ says so.

There is **no OCR here**: the organ does not read glyphs out of pixels, so an
argument value that is only visible in the image is never invented. That is
the reason the image-only result is a template, not a command.

Configuration (environment):

  REBAR_IMAGE_ORGAN      0/false/off/no disables the organ (default on)
  REBAR_IMAGE_LABELS     label registry JSON (default organ/image_labels.json)
  REBAR_IMAGE_TOPK       shortlist size handed to the verifier (default 5)
  REBAR_IMAGE_MIN_CONF   top-1 probability floor (default 0.15)
  REBAR_IMAGE_MIN_MARGIN top-1 minus top-2 probability floor (default 0.03)
  REBAR_VISION_MODEL     tower export folder (default <ONNX models>/vision_tower)

CLI: ``python -m organ.image_organ --image shot.png [--text "..."] [--json]``.
"""
import json
import os
import re
import sys
import time

ENV = "REBAR_IMAGE_ORGAN"
LABELS_ENV = "REBAR_IMAGE_LABELS"
TOPK_ENV = "REBAR_IMAGE_TOPK"
MIN_CONF_ENV = "REBAR_IMAGE_MIN_CONF"
MIN_MARGIN_ENV = "REBAR_IMAGE_MIN_MARGIN"

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LABELS = os.path.join(HERE, "image_labels.json")

OOV_IDS = ("none", "oov", "other", "unknown")
TRUTHY = ("1", "true", "yes", "on")
_SLOT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TEXT_CACHE = {}
_TEXT_CACHE_MAX = 64
_IMAGE_CACHE = {}
_IMAGE_CACHE_MAX = 64


def enabled(environ=None):
    """Whether the opt-in gate is on in this environment."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV)
    if raw is None:
        return True
    return str(raw).strip().lower() not in ("0", "false", "no", "off", "")


def _number(env, name, default, cast):
    try:
        return cast(env.get(name, default))
    except (TypeError, ValueError):
        return default


def slots(template):
    """Slot names of a canonical template, in order, without duplicates."""
    out = []
    for name in _SLOT.findall(template or ""):
        if name not in out:
            out.append(name)
    return out


def labels(path=None):
    """Load and validate the label registry.

    Each entry is ``{id, prompt, text}``: ``prompt`` is the canonical template
    the class stands for, ``text`` the caption the image tower is compared
    with (defaults to the prompt). A bare string entry is a prompt with no
    caption of its own.
    """
    path = path or os.environ.get(LABELS_ENV) or DEFAULT_LABELS
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    if not isinstance(rows, list) or not rows:
        raise ValueError("%s: expected a non-empty list of labels" % path)
    out = []
    seen = set()
    for row in rows:
        if isinstance(row, str):
            row = {"prompt": row}
        if not isinstance(row, dict):
            raise ValueError("%s: label entries must be objects or strings" % path)
        prompt = str(row.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("%s: every label needs a prompt" % path)
        ident = str(row.get("id") or prompt).strip()
        if ident in seen:
            raise ValueError("%s: duplicate label id %r" % (path, ident))
        seen.add(ident)
        out.append({"id": ident, "prompt": prompt,
                    "text": str(row.get("text") or prompt).strip()})
    return out


def _softmax(values):
    if not values:
        return []
    top = max(values)
    exps = [pow(2.718281828459045, v - top) for v in values]
    total = sum(exps)
    return [v / total for v in exps]


class LocalEncoderBackend:
    """The visual organ's exported SigLIP2/CLIP tower (model/vision_tower.py).

    Same frozen image/text tower the production visual path already loads, so
    the image organ runs by default when that export is installed. Text prompts
    are L2-normalized exactly as in the zero-shot classifier.
    """

    def __init__(self):
        from organ.visual_encoding import _load_tower

        tower = _load_tower()
        if tower is None:
            raise RuntimeError("no exported CLIP/SigLIP tower is installed")
        self._tower = tower
        self.name = "local:%s" % tower.backend

    def logit_scale(self):
        return self._tower.logit_scale

    def embed_image(self, path):
        import numpy as np

        from organ.visual_encoding import _encode_image_features
        from organ.visual_image import load_image_input

        image = load_image_input(path)
        _backend, _feats, vec = _encode_image_features(image)
        if vec is None:
            raise RuntimeError("image encoder returned no vector")
        out = np.asarray(vec, dtype=np.float32)
        return out / max(float(np.linalg.norm(out)), 1e-8)

    def embed_texts(self, texts):
        from organ.visual_encoding import _encode_text_prompts

        feats = _encode_text_prompts(list(texts))
        if feats is None:
            raise RuntimeError("text encoder returned no features")
        return feats


def _result(image, **fields):
    row = {
        "status": "abstain",
        "reason": None,
        "image": image,
        "class_id": None,
        "template": None,
        "command": None,
        "mode": None,
        "values": [],
        "confidence": 0.0,
        "margin": 0.0,
        "oov": False,
        "topk": [],
        "backend": None,
        "ms": 0.0,
        "ocr": False,
    }
    row.update(fields)
    return row


def describe(image, text="", *, label_set=None, backend=None, topk=None,
             min_conf=None, min_margin=None, environ=None):
    """Classify one image and return the structured organ result.

    Passing ``backend`` explicitly is the programmatic path (tests and embedded
    callers); otherwise the organ is on unless ``REBAR_IMAGE_ORGAN=0``.
    """
    started = time.perf_counter()
    env = os.environ if environ is None else environ
    if backend is None and not enabled(env):
        return _result(image, status="disabled", reason="opt_in_required",
                       ms=round(1000 * (time.perf_counter() - started), 2))
    if not image or not os.path.isfile(image):
        return _result(image, status="error", reason="bad_image",
                       ms=round(1000 * (time.perf_counter() - started), 2))
    try:
        registry = label_set if label_set is not None else labels()
    except (OSError, ValueError) as exc:
        return _result(image, status="error", reason="bad_labels:%s" % exc,
                       ms=round(1000 * (time.perf_counter() - started), 2))
    if backend is None:
        try:
            backend = LocalEncoderBackend()
        except Exception as exc:
            return _result(
                image, status="abstain",
                reason="backend_unavailable:%s" % str(exc)[:120],
                ms=round(1000 * (time.perf_counter() - started), 2))
    topk = int(topk if topk is not None else _number(env, TOPK_ENV, 5, int))
    topk = max(1, min(topk, len(registry)))
    min_conf = float(min_conf if min_conf is not None
                     else _number(env, MIN_CONF_ENV, 0.15, float))
    min_margin = float(min_margin if min_margin is not None
                       else _number(env, MIN_MARGIN_ENV, 0.03, float))
    try:
        image_vec = backend.embed_image(image)
        text_vecs = backend.embed_texts([row["text"] for row in registry])
        sims = [float(image_vec @ vec) for vec in text_vecs]
    except Exception as exc:
        return _result(image, status="error", reason="image_unreadable:%s" % str(exc)[:120],
                       backend=getattr(backend, "name", None),
                       ms=round(1000 * (time.perf_counter() - started), 2))
    scale = backend.logit_scale() if hasattr(backend, "logit_scale") else 1.0
    probs = _softmax([sim * scale for sim in sims])
    order = sorted(range(len(registry)), key=lambda i: -probs[i])
    best = order[0]
    confidence = probs[best]
    margin = confidence - probs[order[1]] if len(order) > 1 else confidence
    shortlist = [{"class_id": registry[i]["id"], "score": round(probs[i], 6),
                  "template": registry[i]["prompt"]} for i in order[:topk]]
    common = {
        "class_id": registry[best]["id"],
        "template": registry[best]["prompt"],
        "confidence": round(confidence, 6),
        "margin": round(margin, 6),
        "topk": shortlist,
        "backend": getattr(backend, "name", type(backend).__name__),
    }
    if registry[best]["id"].lower() in OOV_IDS:
        return _result(image, reason="out_of_vocabulary", oov=True, **common,
                       ms=round(1000 * (time.perf_counter() - started), 2))
    if confidence < min_conf or margin < min_margin:
        return _result(image, reason="low_confidence", oov=True, **common,
                       ms=round(1000 * (time.perf_counter() - started), 2))
    template = registry[best]["prompt"]
    names = slots(template)
    if not names:
        return _result(image, status="ok", command=template, mode="verified",
                       **common, ms=round(1000 * (time.perf_counter() - started), 2))
    if not (text or "").strip():
        return _result(image, reason="arguments_unresolved", mode="template",
                       **common, ms=round(1000 * (time.perf_counter() - started), 2))
    from .canonical_verify import verify
    candidates = [row["template"] for row in shortlist]
    command, record = verify(text, "", candidates)
    if record["mode"] == "verified" and command:
        common["template"] = record["template"]
        return _result(image, status="ok", command=command, mode="verified",
                       values=list(record.get("values", [])), **common,
                       ms=round(1000 * (time.perf_counter() - started), 2))
    return _result(image, reason="image_text_disagree", mode="template",
                   **common, ms=round(1000 * (time.perf_counter() - started), 2))


def _format(row):
    head = "image organ: %s" % row["status"]
    if row["reason"]:
        head += " (%s)" % row["reason"]
    lines = [head]
    if row["class_id"]:
        lines.append("class:    %s  conf=%.3f margin=%.3f%s" % (
            row["class_id"], row["confidence"], row["margin"],
            "  OOV" if row["oov"] else ""))
    if row["backend"]:
        lines.append("backend:  %s  %.1f ms  (no OCR)" % (row["backend"], row["ms"]))
    if row["template"]:
        lines.append("template: %s" % row["template"])
    if row["command"]:
        lines.append("command:  %s  [%s]" % (row["command"], row["mode"]))
    return "\n".join(lines)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m organ.image_organ",
        description="Classify an image into a canonical command, or abstain.")
    parser.add_argument("--image", required=True, help="image file to read")
    parser.add_argument("--text", default="",
                        help="source text the verifier may copy slot values from")
    parser.add_argument("--labels", default=None, help="label registry JSON")
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--min-conf", type=float, default=None)
    parser.add_argument("--min-margin", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="print the full result")
    parser.add_argument("--require", action="store_true",
                        help="exit 1 when the organ does not return a command")
    args = parser.parse_args(argv)
    row = describe(args.image, args.text, label_set=None if args.labels is None
                   else labels(args.labels), topk=args.topk,
                   min_conf=args.min_conf, min_margin=args.min_margin)
    print(json.dumps(row, indent=2, sort_keys=True) if args.json else _format(row))
    if row["status"] == "error":
        return 1
    if args.require and row["status"] != "ok":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
