"""Spec-driven corpus for decoder format v2 (schema-in-context).

Generates intent rows in the EXISTING {text, target} shape so the
trainer needs no changes: text carries the v2 prompt (facts? +
rendered candidate specs + query), target is the span-grounded
derivation + " >> " + canonical sentence (the trace format the
decoder already parses). Values are rendered verbatim into the
query, so every derivation field is a span of the text by
construction; fields not rendered stay out of the derivation
(omit, never guess -- the needle rule). Held-out tool families
(--exclude-tools) are the M3 generalisation split: specs the
generator never trains on, evaluated later through the same
renderer.
"""
import argparse
import datetime
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "model")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from organ.render import render_specs  # noqa: E402
import intent_data  # noqa: E402,F401  (banks + messy transforms)

PLACES = ["office", "home", "warehouse", "store", "Rome", "Berlin"]
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday")


def registry_specs(exclude=()):
    cands = [
        os.path.join(ROOT, "..", "rebar-mcp", "rebartools",
                     "tools_registry.json"),
        os.path.join(ROOT, "tool_system", "rebartools",
                     "tools_registry.json"),
    ]
    for p in cands:
        if os.path.exists(p):
            reg = json.load(open(p))
            return [t for t in reg["tools"] if t["name"] not in exclude], p
    raise SystemExit("no tools_registry.json found")


def _slot_value(rng, spec, field, ftype, facts_date):
    """(surface_in_query, derivation_value) for one field."""
    nouns = (spec.get("nouns") or {})
    if field in ("title", "item") or ftype == "keyword":
        pool = (list(nouns.get("specific") or [])
                + list(nouns.get("generic") or [])
                + intent_data.SHOPPING_ITEMS)
        v = rng.choice(pool)
        return v, v
    if ftype == "person":
        v = rng.choice(intent_data.PEOPLE)
        return v, v
    if ftype == "place":
        v = rng.choice(PLACES)
        return v, v
    if ftype == "money":
        n = rng.choice([5, 9, 12, 25, 40, 75, 120, 250, 800, 1200, 2400])
        return ("%d dollars" % n if n >= 100 else "$%d" % n), str(n)
    if ftype == "number":
        n = rng.randrange(1, 30)
        return str(n), str(n)
    if ftype == "time":
        v = "%02d:%02d" % (rng.randrange(7, 22), rng.choice([0, 15, 30, 45]))
        return v, v
    if ftype == "date":
        base = facts_date or datetime.date(2026, 12, 11)
        d = base + datetime.timedelta(days=rng.randrange(0, 240))
        iso = d.isoformat()
        if facts_date is not None and rng.random() < 0.3:
            delta = (d - facts_date).days
            if delta == 0:
                return "today", iso
            if delta == 1:
                return "tomorrow", iso
            return WEEKDAYS[d.weekday()], iso
        return iso, iso
    v = rng.choice(["net5", "standard", "basic", "premium"])
    return v, v


def _render_sentence(rng, spec, fills, shuffle_anchors=False):
    """fills: {field: (surface, value)}. Returns the clean sentence."""
    entry = (spec.get("phrasing") or [None])[0]
    lead, anchors = entry[0], (entry[1] if len(entry) > 1 else {})
    text = lead
    for f, (surface, _v) in fills.items():
        text = text.replace("{%s}" % f, surface)
    tail = []
    keys = [k for k in anchors if k in fills]
    if shuffle_anchors:
        rng.shuffle(keys)
    for k in keys:
        tail.append(anchors[k].replace("{v}", fills[k][0]))
    return text + (" " + " ".join(tail) if tail else "")


def _derivation(spec, fills):
    parts = ["tool %s" % spec["name"], "action create"]
    for f in (spec.get("fields") or {}):
        if f in fills:
            parts.append("%s %s" % (f, fills[f][1]))
    return " | ".join(parts)


def _syllable_word(rng):
    cons = "bcdfgklmnprstvz"
    vows = "aeiou"
    return "".join(rng.choice(cons) + rng.choice(vows)
                   for _ in range(rng.choice([2, 2, 3])))


def synthetic_specs(rng, count, taken):
    """Invented tool families (decv3 data, plans/rebar-benchmarks.md
    step 4): tool names, field sets and field names that exist nowhere
    in the real registry, so tool identity and field names exist only
    in the rendered spec in the prompt and must be copied from it.
    This is the cure for the M3 negative: with only real tools, the
    model memorized identities and ignored specs (decv2h routed
    projects->goals). Shapes mirror the real registry: plural tool
    name, a keyword headline field in the lead, typed anchor fields.
    """
    taken = set(taken)
    made = []
    leads = ["create a {sing} called {%s}", "create a {sing} for {%s}",
             "record a {sing} for {%s}", "log a {sing} called {%s}",
             "add a {sing} named {%s}"]
    pool = [(["owner", "contact", "person"], "person"),
            (["amount", "cost", "price", "fee"], "money"),
            (["due", "deadline"], "date"),
            (["at"], "time"),
            (["count", "qty"], "number"),
            (["place", "venue"], "place"),
            (["category", "kind"], "value")]
    tries = 0
    while len(made) < count and tries < count * 40:
        tries += 1
        sing = _syllable_word(rng)
        name = sing + "s"
        if name in taken:
            continue
        taken.add(name)
        # The headline stays title/item: the registry validator requires
        # keyword-type fields to carry one of those names (extraction
        # keys on them). Invention lives in the tool name and the typed
        # anchor field names, which is where identity is learned anyway.
        headline = rng.choice(["title", "item"])
        fields = {headline: "keyword"}
        anchors = {}
        for names, ftype in rng.sample(pool, rng.randrange(1, 4)):
            fname = rng.choice(names)
            if rng.random() < 0.25:
                fname = _syllable_word(rng)
            if fname in fields:
                continue
            fields[fname] = ftype
            if ftype == "time":
                anchors[fname] = "at {v}"
            elif ftype == "place":
                anchors[fname] = "%s {v}" % fname
            else:
                anchors[fname] = "%s {v}" % fname
        lead = (rng.choice(leads) % headline).replace("{sing}", sing)
        made.append({
            "name": name,
            # The validator's required keys, filled plausibly: a synthetic
            # spec must survive ToolCtl(registry=...) construction (the
            # negative-row filter builds one), not just render.
            "keywords": [sing],
            "archive": "%s.json" % name,
            "id_prefix": sing[:8],
            "fields": fields,
            "phrasing": [[lead, anchors]],
            "actions": ["create", "edit", "delete", "query"],
            "nouns": {"specific": [], "generic": [sing]},
            "synthetic": True,
        })
    return made


def make_rows(count, seed, specs, include=None):
    rng = random.Random(seed)
    pool_specs = [s for s in specs if include is None or s["name"] in include]
    if not pool_specs:
        raise SystemExit("no specs to generate from")
    rows, skipped = [], 0
    while len(rows) < count:
        spec = rng.choice(pool_specs)
        facts_date = None
        facts = None
        if rng.random() < 0.5:
            facts_date = datetime.date(2026, 1, 1) + datetime.timedelta(
                days=rng.randrange(0, 340))
            facts = "date: %s %s; locale: en-US" % (
                facts_date.isoformat(),
                facts_date.strftime("%a"))
        fills = {}
        for fname, ftype in (spec.get("fields") or {}).items():
            if ftype == "boolean":
                continue  # done is state, not a span: never rendered
            # headline field always rendered into the lead; anchor fields
            # rendered with prob 3/4, omitted otherwise (omit-don't-guess)
            entry = (spec.get("phrasing") or [None])[0]
            lead = entry[0] if entry else ""
            in_lead = ("{%s}" % fname) in lead
            if in_lead or rng.random() < 0.75:
                fills[fname] = _slot_value(rng, spec, fname, ftype,
                                            facts_date)
        clean = _render_sentence(rng, spec, fills)
        deriv = _derivation(spec, fills)
        # span grounding by construction: every derivation value is a
        # surface in the clean sentence, or the relative-date ISO it
        # was derived from (the needle derivation shape)
        for f, (_surface, value) in fills.items():
            if value not in clean and _surface not in clean:
                skipped += 1
                clean = None
                break
        if clean is None:
            continue
        query = intent_data.messy(clean, rng)
        others = rng.sample([s for s in specs if s["name"] != spec["name"]],
                            min(len(specs) - 1, rng.randrange(0, 5)))
        cand = others + [spec]
        rng.shuffle(cand)
        text = ("\n".join(([facts] if facts else [])
                          + [render_specs(cand), query]))
        rows.append({"text": text,
                     "target": deriv + " >> " + clean,
                     "family": spec["name"], "tool": spec["name"]})
    return rows, skipped


def negative_rows(count, seed, specs, ctl=None):
    """Off-topic rows, doorman-filtered when a ctl is given: a phrase the
    deterministic engine already answers is not a negative (intent_data
    has filtered this way since v1; unfiltered, ~2% of rows taught
    `none` for routable requests)."""
    rng = random.Random(seed + 777)
    rows, tries = [], 0
    while len(rows) < count and tries < count * 20:
        tries += 1
        q = rng.choice(intent_data.NO_INTENT)
        q = q.replace("{a}", rng.choice(intent_data.SHOPPING_ITEMS))
        q = q.replace("{bk}", rng.choice(
            ["the navigation book", "dune", "a novel"]))
        if ctl is not None and ctl.handle(q).get("status") == "done":
            continue
        cand = rng.sample(specs, min(len(specs), rng.randrange(1, 6)))
        rows.append({"text": render_specs(cand) + "\n" + q,
                     "target": "none", "family": "none", "tool": None})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", type=int, default=16000)
    ap.add_argument("--out", default="/data/ornith-byte/longctx/dec-v2")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--exclude-tools", default="",
                    help="comma-separated tool names held out of training "
                         "(the M3 generalisation split)")
    ap.add_argument("--refusal-share", type=float, default=0.125)
    ap.add_argument("--synthetic", type=int, default=0,
                    help="invented tool families to add (decv3 spec-copy "
                         "training; names/fields exist only in prompts)")
    a = ap.parse_args()
    exclude = {x.strip() for x in a.exclude_tools.split(",") if x.strip()}
    specs, reg_path = registry_specs(exclude)
    if a.synthetic:
        specs = specs + synthetic_specs(
            random.Random(a.seed + 5), a.synthetic,
            {s["name"] for s in specs})
    n_neg = int(a.docs * a.refusal_share)
    rows, skipped = make_rows(a.docs - n_neg, a.seed, specs)
    import tempfile as _tf
    import rebartools.tool_ctl as _tc
    _ctl = _tc.ToolCtl(user="neg", data=_tf.mkdtemp(prefix="decneg_"),
                       registry={"tools": specs})
    rows += negative_rows(n_neg, a.seed, specs, ctl=_ctl)
    random.Random(a.seed + 1).shuffle(rows)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "train.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    sizes = [len(r["text"]) + len(r["target"]) for r in rows]
    manifest = {"seed": a.seed, "docs": len(rows), "skipped": skipped,
                "registry": reg_path, "excluded": sorted(exclude),
                "tools": sorted({r["tool"] for r in rows if r["tool"]}),
                "mean_bytes": round(sum(sizes) / max(1, len(sizes))),
                "max_bytes": max(sizes or [0])}
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"),
              indent=1)
    print(manifest)


if __name__ == "__main__":
    main()
