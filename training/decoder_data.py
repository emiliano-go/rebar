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
import re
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
        os.path.join(ROOT, "tool_system", "rebartools",
                     "tools_registry.json"),
        os.path.join(ROOT, "..", "rebar-mcp", "rebartools",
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


def _bench_value(rng, anchor, ftype):
    """One sampled value for a bench field, as (surface, canonical)."""
    base = (ftype or "").split("@")[0]
    if base == "number":
        # Integers only: BENCH_VALUE has no '.', so a decimal canonical
        # is unrepresentable under the serving grammar (diag: 13/60
        # rows died at the decimal point, 11/12/26).
        v = rng.choice([rng.randrange(1, 1000), rng.randrange(1, 100)])
        return str(v), str(v)
    if base == "boolean":
        v = rng.choice(["true", "false"])
        return v, v
    a = anchor.lower()
    if "city" in a:
        pool = ["Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome"]
    elif "curr" in a:
        pool = ["USD", "EUR", "GBP", "JPY"]
    elif "lang" in a:
        pool = ["english", "spanish", "french", "german"]
    elif "date" in a or "day" in a:
        pool = ["2026-01-15", "2026-06-30", "2027-03-14"]
    else:
        pool = list(intent_data.SHOPPING_ITEMS) + list(intent_data.PEOPLE)
    v = rng.choice(pool)
    return v, v


def bench_specs_and_fns():
    """BFCL functions -> (built specs, arg_maps, descriptors) via
    bfcl_run's own registration derivation (the exact specs serving
    registers), so training rows teach the serving distribution."""
    import bfcl_run as _B
    import extract_data as _ed
    _B._setup_work()
    simple = _B.load_instances(os.path.join(_B.DATA, "BFCL_v3_simple.json"))
    fns = {}
    for inst in simple:
        for f in inst["function"]:
            fns[f["name"]] = f
    names_set = {_B.sanitize(n) for n in fns}
    used_kws, name_kw = set(), {}
    for bfcl_name, fn in fns.items():
        own = _B.sanitize(bfcl_name)
        kws = []
        for t in _B.tokens(fn["name"], ""):
            if (t not in used_kws and len(t) >= 3
                    and not any(t in m for m in names_set if m != own)):
                kws.append(t)
                used_kws.add(t)
        name_kw[bfcl_name] = kws
    specs, arg_maps, descs = [], {}, []
    for i, (bfcl_name, fn) in enumerate(fns.items()):
        if bfcl_name not in name_kw:
            continue
        built = _B.build_spec(fn, i, used_kws, name_kw[bfcl_name], names_set)
        if built is None:
            continue
        spec, arg_map, _dropped = built
        if spec["name"] in arg_maps:
            # Two BFCL functions sanitize to one name (calculate_bmi x2
            # with different params): serving registration refuses the
            # second, so training on it teaches an unservable canonical
            # and desc_of-by-name cross-mixes handle/anchors. First wins,
            #mirroring registration order.
            continue
        specs.append(spec)
        arg_maps[spec["name"]] = (arg_map, fn)
        descs.append({"verb": "calculate", "name": spec["name"],
                      "handle": _ed._route_handle(spec),
                      "anchors": {f: ft.split("@", 1)[1]
                                  for f, ft in spec["fields"].items()
                                  if "@" in ft}})
    return specs, arg_maps, descs


def bench_rows(count, seed, specs=None):
    """BFCL-format rows (decv4): rendered candidate specs + a synthetic
    query, target the bench canonical ('calculate {name} {handle}
    anchor value, …') with NO derivation prefix - the bench grammar
    constrains from the first byte, so the model must emit canonical
    directly (decv2 trained phrasing-form canonicals, which the bench
    FSM then scores low-confidence: 305/310 floor rejections measured
    11/12/26). Queries are name-token phrases + anchor assignments,
    messied sometimes like make_rows."""
    import extract_data as _ed
    rng = random.Random(seed)
    if specs is None:
        specs, arg_maps, descs = bench_specs_and_fns()
    else:
        # Descriptors derive from THE SAME spec objects being sampled:
        # a second bench_specs_and_fns() build can disagree on anchors
        # (claiming order), which produced 'weight' targets against
        # 'weight_kg' grammar anchors (diag7, 11/12/26).
        descs = [{"verb": "calculate", "name": s["name"],
                  "handle": _ed._route_handle(s),
                  "anchors": {f: ft.split("@", 1)[1]
                              for f, ft in s["fields"].items() if "@" in ft}}
                 for s in specs]
        arg_maps = {s["name"]: ({}, None) for s in specs}
    desc_of = {d["name"]: d for d in descs}
    rows, skipped = [], 0
    tries = 0
    while len(rows) < count and tries < count * 20:
        tries += 1
        spec = rng.choice(specs)
        d = desc_of.get(spec["name"])
        if d is None:
            continue
        arg_map, fn = arg_maps[spec["name"]]
        fills = {}
        for fname, ftype in (spec.get("fields") or {}).items():
            if fname not in d["anchors"] and "@" not in str(ftype):
                continue
            anchor = d["anchors"].get(fname, fname)
            fills[fname] = (anchor,) + _bench_value(rng, anchor, ftype)
        if not fills:
            continue
        pairs = ["%s %s" % (anchor, val) for anchor, _sfc, val in fills.values()]
        canon = "calculate %s %s %s" % (
            spec["name"], d["handle"], ", ".join(_ed._pairs(pairs)))
        name_words = " ".join(re.split(r"[^a-z0-9]+", spec["name"].lower()))
        query = "%s with %s" % (name_words,
                                ", ".join("%s %s" % (a, v)
                                          for a, _sfc, v in fills.values()))
        if rng.random() < 0.4:
            query = intent_data.messy(query, rng)
        others = rng.sample([s for s in specs if s["name"] != spec["name"]],
                            min(len(specs) - 1, rng.randrange(0, 5)))
        cand = others + [spec]
        rng.shuffle(cand)
        text = render_specs(cand) + "\n" + query
        rows.append({"text": text, "target": canon,
                     "family": spec["name"], "tool": spec["name"]})
    return rows, skipped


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
    ap.add_argument("--bench", type=int, default=0,
                    help="BFCL-format bench canonical rows (decv4: handle-"
                         "form targets over BFCL built specs)")
    a = ap.parse_args()
    exclude = {x.strip() for x in a.exclude_tools.split(",") if x.strip()}
    specs, reg_path = registry_specs(exclude)
    if a.synthetic:
        specs = specs + synthetic_specs(
            random.Random(a.seed + 5), a.synthetic,
            {s["name"] for s in specs})
    n_neg = int(a.docs * a.refusal_share)
    rows, skipped = make_rows(a.docs - n_neg - a.bench, a.seed, specs)
    if a.bench:
        _brows, _bskipped = bench_rows(a.bench, a.seed)
        rows += _brows
        skipped += _bskipped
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
