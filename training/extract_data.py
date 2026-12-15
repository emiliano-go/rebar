"""Cross-tool extractor training data (wall 3: one decoder across vocabularies).

Families and their canonical shapes (the decoder emits these; the doorman
parses them; humans never see them):
- SNIPS (7 intents): REAL train utterances -> "{verb} {name tokens}
  {anchor} {value} ..." via the exact snips_run spec derivation (contract
  v3 anchored value fields). Grading semantics = snips_run.
- BFCL (call-tools): REAL questions -> "{verb} {name tokens} with
  {anchor} {value} ..." via the exact bfcl_run derivation. Grading = bfcl.
- Battery families (13 personal tools): the intent_data messy() pipeline
  (unchanged canonicals - the frozen battery is in this distribution).
- Negatives: BFCL irrelevance questions (real no-intent asks) and the
  intent_data NO_INTENT families -> "none".

Every canonical family is VERIFIED before training rows are emitted: the
canonical must route to its tool and the record must carry the slot values
(the benchmarks' own grading semantics).
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import os
import random
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tool_system"))

try:
    from rebartools import tool_ctl
except ImportError:  # flat layout (pre-split)
    import tool_ctl
import intent_data
from snips_run import (INTENT_VERBS, field_of, load as snips_load,
                       utt_and_slots, distinctive_tokens)
import bfcl_run

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/ornith-byte/intent_x"
SEED = 0


def battery_path():
    """The frozen paraphrase battery, from the repository root.

    HERE is training/, so HERE/tool_system does not exist: the exclusion set was
    empty and every battery text stayed in the training corpus. The battery lives
    beside the tool system at the root, which is where intent_data reads it too.
    """
    return os.path.join(os.path.dirname(HERE), "tool_system",
                        "paraphrase_battery.json")


def snips_specs():
    """The exact snips_run derivation, replicated so the canonicals are
    built against the specs the benchmark actually registers."""
    snakes = {i: re.sub(r"(?<=[a-z])(?=[A-Z])", "_", i).lower()
              for i in INTENT_VERBS}
    used_kws, name_kws = set(), {}
    for intent in INTENT_VERBS:
        kws = [t for t in re.findall(r"[A-Z][a-z]+", intent)
               if t.lower() not in used_kws and len(t) >= 3
               # sibling-safe: a token inside another intent's snake name
               # would fire on that sibling's canonical and tie the route
               and not any(t.lower() in s for o, s in snakes.items()
                           if o != intent)]
        for t in kws:
            used_kws.add(t.lower())
        name_kws[intent] = [t.lower() for t in kws]
    specs = {}
    for intent in INTENT_VERBS:
        tr, va = snips_load(intent)
        tr_texts = [utt_and_slots(u)[0] for u in tr]
        tr_all = " ".join(t.lower() for t in tr_texts)
        snake = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", intent).lower()
        kws = [snake] + list(name_kws[intent])
        for t in distinctive_tokens(tr_texts):
            if len(kws) >= 14:
                break
            if t not in kws and t not in used_kws:
                kws.append(t)
                used_kws.add(t)
        slot_types = set()
        for u in tr:
            for seg in u["data"]:
                if "entity" in seg:
                    slot_types.add(seg["entity"])
        fields = {}
        for st in sorted(slot_types):
            f = field_of(st)
            if f and f.startswith("number@"):
                fields[st] = f
            else:
                fields[st] = "value@" + st.lower()
        if "title" not in fields and "rest" not in fields:
            fields["title"] = "keyword"
            fields["rest"] = "value"
        specs[intent] = {
            "name": intent, "keywords": kws,
            "strong_keywords": [snake] + [
                t for t in name_kws[intent] if t in tr_all],
            "verbs": {"create": INTENT_VERBS[intent]},
            "archive": "snips_%s.json" % intent,
            "actions": ["create"], "fields": fields,
            "id_prefix": re.sub(r"(?<=[a-z])(?=[A-Z])", "", intent)[:4].lower(),
            "nouns": {"specific": [w for w in re.findall(
                r"[A-Z][a-z]+", intent) if len(w) >= 3][:6], "generic": []}}
    return specs


def bfcl_specs():
    """The exact bfcl_run derivation phase (name-token claiming, build_spec)."""
    simple = bfcl_run.load_instances(
        os.path.join(bfcl_run.DATA, "BFCL_v3_simple.json"))
    gold = bfcl_run.gold_map(
        os.path.join(bfcl_run.DATA, "gold_simple.json"))
    base = tool_ctl.ToolCtl(user="xdata", data="/tmp/extract_x/base")
    used_kws = set()
    for t in base.registry["tools"]:
        used_kws.update(t["keywords"])
        used_kws.update(t.get("strong_keywords", []))
    fns = {}
    for inst in simple:
        for f in inst["function"]:
            fns[f["name"]] = f
    names_set = {bfcl_run.sanitize(n) for n in fns}
    name_kw, out, names_seen = {}, {}, set()
    for bfcl_name, fn in fns.items():
        own = bfcl_run.sanitize(bfcl_name)
        kws = []
        for t in bfcl_run.tokens(fn["name"], ""):
            if (t not in used_kws and len(t) >= 3
                    and not any(t in m for m in names_set if m != own)):
                kws.append(t)
                used_kws.add(t)
        name_kw[bfcl_name] = kws
    for i, (bfcl_name, fn) in enumerate(fns.items()):
        built = bfcl_run.build_spec(fn, i, used_kws, name_kw[bfcl_name],
                                     names_set)
        if built is None:
            continue
        spec, arg_map, dropped = built
        if spec["name"] in names_seen:
            # sanitize can collapse two function names; the one-at-a-time
            # runner refuses the duplicate at registration - same here
            continue
        names_seen.add(spec["name"])
        out[bfcl_name] = (spec, arg_map, dropped)
    return simple, gold, out


def bfcl_eval_ids(data=None):
    """Instance ids bfcl_run evaluates, read from the files it scores.

    Training on these questions trains on the benchmark. Kept as a function over
    the eval files rather than a hardcoded list so a new eval file is held out
    without anyone remembering to update this.
    """
    data = data or bfcl_run.DATA
    ids = set()
    for name in ("BFCL_v3_simple.json", "BFCL_v3_irrelevance.json"):
        path = os.path.join(data, name)
        if os.path.exists(path):
            ids.update(str(inst["id"]) for inst in
                       bfcl_run.load_instances(path))
    return ids


def bfcl_holdout(instances, eval_ids):
    """The instances training may use: every eval id is removed."""
    return [inst for inst in instances
            if str(inst.get("id")) not in eval_ids]


BAD_VAL = re.compile(r"[,.!?;]|\s+(?:and|with|of|for|is|was|given|using|where)\b",
                      re.IGNORECASE)


def _route_handle(spec, n=5):
    """The tool's own claimed keywords - unique by construction (the
    global claiming gives every keyword to exactly one tool). The raw
    spec name is NOT included: shared name tokens ('convert' in two
    siblings' names) substring-feed the sibling its claimed keywords
    and tie or win the route."""
    kws = [k for k in spec.get("keywords", []) if len(k) >= 4][:n]
    return " ".join(kws)


def _pairs(pairs):
    """Order 'anchor value' pairs so one ending in a 3+ letter word is
    LAST: the create path's novel-noun rule (tools with a title field)
    needs a name candidate in noun position (before comma/end) - a
    number-final canonical ('... year 1991') has none. When NO value
    qualifies, emit the pairs as-is anyway: per-item verification is the
    honest filter (tools without a title field accept number-final)."""
    def letter_end(v):
        return re.search(r"[a-z]{3,}$", str(v).strip().lower())
    good = [p for p in pairs if letter_end(p.split(" ", 1)[1])]
    bad = [p for p in pairs if not letter_end(p.split(" ", 1)[1])]
    return bad + good


def snips_canonical(intent, slots, spec):
    """Machine canonical: verb + snake_case intent name (the owner's
    unique strong keyword, a pure canonical handle) + own keywords + one
    'anchor value' pair per slot, COMMA-separated (the anchored value
    regex stops at commas). Values the regex would truncate make the
    item untypable -> None."""
    verb = INTENT_VERBS[intent][0]
    snake = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", intent).lower()
    parts = [verb, snake, _route_handle(spec, 4)]
    pairs = []
    for st in sorted(slots):
        ftype = spec["fields"].get(st)
        if not ftype or "@" not in ftype:
            continue
        if BAD_VAL.search(slots[st]):
            return None
        anchor = ftype.split("@", 1)[1]
        pairs.append("%s %s" % (anchor, slots[st]))
    pairs = _pairs(pairs)
    if pairs is None:
        return None
    return " ".join(parts + [", ".join(pairs)])


def bfcl_canonical(bfcl_name, args, spec):
    verb = "calculate"
    parts = [verb, spec["name"], _route_handle(spec)]
    pairs = []
    for arg in sorted(args):
        ftype = spec["fields"].get(arg, "")
        if "@" not in ftype:
            continue
        if isinstance(args[arg], str) and BAD_VAL.search(args[arg]):
            return None
        anchor = ftype.split("@", 1)[1]
        pairs.append("%s %s" % (anchor, args[arg]))
    pairs = _pairs(pairs)
    if pairs is None:
        return None
    return " ".join(parts + [", ".join(pairs)])


def grade_snips(rec, slots, spec):
    """snips_run's grading semantics, mirrored exactly: place slots
    exact-match, numeric slots numeric-match, word-number/date slot
    values count as misses (the benchmark's own convention)."""
    got_vals = [str(v).strip().lower() for v in rec.values()
                if isinstance(v, str)]
    got_nums = [v for v in rec.values() if isinstance(v, (int, float))]
    for st, val in slots.items():
        v = val.strip().lower()
        f = field_of(st)
        if f and (f.startswith("number@") or f.startswith("date")
                  or f == "place"):
            got = None
            if f == "place":
                got = [g for g in got_vals if g == v]
            elif re.match(r"-?\d+(\.\d+)?$", v):
                got = [g for g in got_nums
                       if abs(float(g) - float(v)) < 1e-6]
            if not got:
                return False
        else:
            if v not in got_vals and not any(v in g for g in got_vals if g):
                return False
    return True


def grade_bfcl(rec, args, arg_map):
    for arg, val in args.items():
        got = rec.get(arg_map.get(arg, arg))
        if isinstance(val, (int, float)):
            if not (isinstance(got, (int, float))
                    and abs(float(got) - float(val)) < 1e-6):
                return False
        elif val:
            if not (isinstance(got, str)
                    and got.strip().lower() == str(val).strip().lower()):
                return False
    return True


def main():
    rng = random.Random(SEED)
    os.environ["REBAR_TOTEM"] = "0"
    specs = snips_specs()
    simple, gold, bfcl = bfcl_specs()
    registry = {"tools": [s for s, _, _ in bfcl.values()]
                + list(specs.values())}
    root = "/tmp/extract_x/verify"
    shutil.rmtree("/tmp/extract_x", ignore_errors=True)
    ctl = tool_ctl.ToolCtl(user="default", data=root, registry=registry)

    rows, seen = [], set()
    battery_texts = set()
    bp = battery_path()
    if os.path.exists(bp):
        d = json.load(open(bp))
        for it in d.get("items", d if isinstance(d, list) else []):
            battery_texts.add(it["text"].strip().lower())

    def add(text, target):
        key = (text.strip().lower(), target)
        if key in seen or text.strip().lower() in battery_texts:
            return
        seen.add(key)
        rows.append({"text": text, "target": target})

    # --- SNIPS: real train utterances -> canonicals (EVERY one verified;
    # only passing items are emitted - per-item honesty, no family block) ---
    for intent in INTENT_VERBS:
        tr, va = snips_load(intent)
        spec = specs[intent]
        fam_ok = fam_total = 0
        for u in tr:
            text, slots = utt_and_slots(u)
            canon = snips_canonical(intent, slots, spec)
            if not canon:
                continue
            fam_total += 1
            r = ctl.handle(canon)
            if r.get("status") == "pending_confirm":
                rec = dict((ctl.pending or {}).get("changes") or {})
            else:
                rec = r.get("record") or {}
            good = (r.get("tool") == intent
                    and r.get("status") in ("done", "pending_confirm")
                    and grade_snips(rec, slots, spec))
            while ctl.pending:
                ctl.handle("wait")
            if good:
                fam_ok += 1
                add(text, canon)
                for _ in range(2):
                    add(intent_data.messy(text, rng), canon)
        print("verify snips %-22s %d/%d" % (intent, fam_ok, fam_total))

    # --- BFCL: real questions -> canonicals from gold (EVERY one verified) ---
    eval_ids = bfcl_eval_ids()
    simple_train = bfcl_holdout(simple, eval_ids)
    print("bfcl: %d of %d simple instances held out (eval file), %d for training"
          % (len(simple) - len(simple_train), len(simple), len(simple_train)))
    bfcl_rows = []
    for inst in simple_train:
        q = inst["question"][0][0]["content"]
        gname = inst["function"][0]["name"]
        if gname not in bfcl:
            continue
        gts = gold.get(inst["id"]) or []
        if not gts or list(gts[0].keys())[0] != gname:
            continue
        args = {}
        for arg, vals in gts[0][gname].items():
            pick = [v for v in vals if v != ""] or [None]
            if pick[0] is not None:
                args[arg] = pick[0]
        if not args:
            continue
        spec, arg_map, dropped = bfcl[gname]
        if any(a in dropped for a in args):
            continue
        canon = bfcl_canonical(gname, args, spec)
        if not canon:
            continue
        bfcl_rows.append((q, canon, gname, args, arg_map))
    fam_ok = fam_total = 0
    for q, canon, _gname, args, arg_map in bfcl_rows:
        r = ctl.handle(canon)
        rec = r.get("record") or {}
        good = (r.get("status") == "done"
                and grade_bfcl(rec, args, arg_map))
        while ctl.pending:
            ctl.handle("wait")
        fam_total += 1
        if good:
            fam_ok += 1
            add(q, canon)
            for _ in range(12):
                add(intent_data.messy(q, rng), canon)
    print("verify bfcl canonicals %d/%d" % (fam_ok, fam_total))

    # --- battery families (personal tools) ---
    for _ in range(4000):
        canon, bases = intent_data.CANONICALS[rng.randrange(
            len(intent_data.CANONICALS))]
        base = rng.choice(bases)
        text = intent_data.messy(base, rng)
        add(text, canon)

    # --- negatives: BFCL irrelevance (real) + NO_INTENT families ---
    irrel = bfcl_run.load_instances(
        os.path.join(bfcl_run.DATA, "BFCL_v3_irrelevance.json"))
    irrel_train = bfcl_holdout(irrel, eval_ids)
    print("bfcl: %d of %d irrelevance instances held out (eval file), %d kept"
          % (len(irrel) - len(irrel_train), len(irrel), len(irrel_train)))
    for inst in irrel_train:
        add(inst["question"][0][0]["content"], "none")
    kept = dropped = 0
    for _ in range(2000):
        sent = intent_data.NO_INTENT[rng.randrange(
            len(intent_data.NO_INTENT))]
        text = intent_data.messy(sent, rng)
        r = ctl.handle(text)
        if r.get("status") == "abstain":
            add(text, "none")
            kept += 1
        else:
            dropped += 1
    print("negatives: kept %d doorman-refused, dropped %d doorman-handled"
          % (kept, dropped))

    rng.shuffle(rows)
    n_val = max(60, len(rows) // 20)
    val, train = rows[:n_val], rows[n_val:]
    os.makedirs(OUT, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open(os.path.join(OUT, "%s.jsonl" % name), "w") as fh:
            for row in part:
                fh.write(json.dumps(row) + "\n")
    print("train: %d  val: %d  (%s)" % (len(train), len(val), OUT))


if __name__ == "__main__":
    main()
