#!/usr/bin/env python3
"""SNIPS NLU benchmark (2017 custom intent engines) adapted run.

Setting: a clean 7-tool registry - one tool per SNIPS intent, derived
from the TRAIN split only (intent name tokens + distinctive train
tokens), graded on the VALIDATE split (100 utterances x 7). The
benchmark's headline metric is intent accuracy (route); action and
args rungs are the same ladder as BFCL, graded honestly against the
model's one-keyword+one-value field grammar (same-typed slot extras
are counted untypable, not silently dropped).

Protocol honesty: SNIPS slot values are open vocabulary (tracks,
restaurants, movies) - the model's noun-position/novel path proposes
them, and a pending_confirm proposal IS a correct extraction (the
confirm gate is doctrine, the proposal is the slot value).
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import os
import re
import shutil
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

WORK = "/tmp/snips_rebar"
REG = os.path.join(WORK, "registry.json")


def _setup_work():
    """Provision the isolated workdir. Called from main() ONLY: importing
    this module must stay side-effect-free - extract_data imports both
    runners, so a module-level rmtree here (or in bfcl_run) used to be
    able to wipe a CONCURRENT gate's live workdir mid-run."""
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "data", "users", "snips"), exist_ok=True)
    base_reg = json.load(open(tool_ctl.BUNDLED))
    # clean benchmark registry: only the model's minimum machinery, no
    # shipped tools
    base_reg["tools"] = []
    json.dump(base_reg, open(REG, "w"))
    os.environ["REBAR_REGISTRY_FILE"] = REG
    # The tool server enforces its own bounds: this bench's workspace is the
    # isolated WORK tree, and registering the SNIPS intents as tools is the
    # deployment broad mode exists for (same knobs bfcl_run sets).
    roots = [p for p in (os.environ.get("REBAR_MCP_ALLOWED_ROOTS") or "")
             .split(os.pathsep) if p]
    if WORK not in roots:
        roots.append(WORK)
    os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(roots)
    os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")


import rebartools.tool_ctl as tool_ctl  # noqa: E402
import bench_metrics as _bm  # noqa: E402

# extract_data is imported at module level for its spec-derivation
# helpers. Its own imports of this module and bfcl_run execute second
# copies of both runners; since the WORK wipes now live in
# _setup_work(), those copies are harmless (no side effects at import).
DATA = "/data/nlu-benchmark/2017-06-custom-intent-engines"

STOP = set("""the a an of for with given and to in is are that this from on or
be by as at it using use can you me my your please want need would could
song songs track tracks what which when where how i'd like some any""".split())

# the call verbs measured from the train split (per-intent, honest:
# each intent's own imperative family)
INTENT_VERBS = {
    "AddToPlaylist": ["add", "put", "queue", "include"],
    "BookRestaurant": ["book", "reserve", "find", "get", "make"],
    "GetWeather": ["get", "check", "show", "tell", "whats", "what"],
    "PlayMusic": ["play", "start", "put", "listen", "begin"],
    "RateBook": ["rate", "give", "award", "score"],
    "SearchCreativeWork": ["find", "search", "look", "show", "get"],
    "SearchScreeningEvent": ["find", "search", "show", "get", "look"],
}

# after INTENT_VERBS: extract_data does `from snips_run import
# INTENT_VERBS` at its module level, so this import must sit BELOW that
# definition or a module-order init breaks (fine as __main__, broken
# when snips_run itself is imported first)




# slot-type -> model field mapping (one per type; extras untypable)
SLOT_FIELDS = [
    ("place", ("city", "state", "country", "current_location",
               "location_name", "geographic_poi")),
    ("date", ("timeRange", "date")),
    ("number@rating", ("rating_value", "best_rating", "party_size_number")),
    ("number@year", ("year",)),
    ("title", ("entity_name", "track", "restaurant_name", "movie_name",
               "object_name", "playlist", "album", "artist", "cuisine",
               "served_dish", "facility", "poi", "service", "sort")),
    ("rest", ("music_item", "playlist_owner", "condition_description",
              "object_type", "object_select", "spatial_relation",
              "party_size_description", "restaurant_type", "movie_type",
              "object_part_of_series_type", "object_location_type",
              "rating_unit", "condition_temperature")),
]


def utt_and_slots(item):
    """(text, {slot_type: value}) from a SNIPS segmented utterance."""
    text, slots = "", {}
    for seg in item["data"]:
        text += seg["text"]
        if "entity" in seg:
            if seg["entity"] not in slots:
                slots[seg["entity"]] = seg["text"].strip()
    return text.strip(), slots


def load(intent):
    tr = json.load(open(os.path.join(DATA, intent, "train_%s.json" % intent)))[intent]
    va = json.load(open(os.path.join(DATA, intent, "validate_%s.json" % intent)))[intent]
    return tr, va


def distinctive_tokens(train_texts, n=10):
    """train-split tokens distinctive to this intent (simple TF, the
    benchmark's own train/valid split is the derivation protocol)."""
    cnt = Counter()
    for t in train_texts:
        for w in re.findall(r"[a-z']+", t.lower()):
            if w not in STOP and len(w) >= 3:
                cnt[w] += 1
    return [w for w, _ in cnt.most_common(n)]


def field_of(slot_type):
    for ftype, names in SLOT_FIELDS:
        if slot_type in names:
            return ftype
    return None


# before main(): extract_data's module init pulls INTENT_VERBS,
# field_of, load, utt_and_slots and distinctive_tokens from THIS module,
# so the import must sit below all their definitions (module-order
# safety) but above main() (its transitive module-level WORK wipes must
# not destroy a live data directory mid-run)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "training"))
import extract_data as _ed  # noqa: E402


def slot_matches(f, v, got_vals, got_nums):
    """(exact, substring) for one slot value against extracted fields."""
    if f == "place":
        hit = v in got_vals
        return hit, hit
    if f.startswith("number@") and re.match(r"-?\d+(\.\d+)?$", v):
        hit = any(
            abs(float(g) - float(v)) < 1e-6
            for g in got_nums
            if isinstance(g, (int, float)))
        return hit, hit
    exact = v in got_vals
    substring = exact or any(v in g for g in got_vals if g)
    return exact, substring


def main():
    _setup_work()
    os.environ.setdefault("REBAR_PROVENANCE", "1")
    ctl = tool_ctl.ToolCtl(user="snips", data=os.path.join(WORK, "data"))
    tools, golds = {}, []
    used_kws = set()
    _used_prefs = set()
    # derivation phase 1: every intent's camelCase NAME tokens claim
    # globally first (AddToPlaylist -> add, playlist). A token inside
    # another intent's snake name is not claimable - it would fire on
    # that sibling's canonical and tie the route.
    snakes = {i: re.sub(r"(?<=[a-z])(?=[A-Z])", "_", i).lower()
              for i in INTENT_VERBS}
    name_kws = {}
    for intent in INTENT_VERBS:
        kws = [t for t in re.findall(r"[A-Z][a-z]+", intent)
               if t.lower() not in used_kws and len(t) >= 3
               and not any(t.lower() in s for o, s in snakes.items()
                           if o != intent)]
        for t in kws:
            used_kws.add(t.lower())
        name_kws[intent] = [t.lower() for t in kws]
    for intent in INTENT_VERBS:
        tr, va = load(intent)
        tr_texts = [utt_and_slots(u)[0] for u in tr]
        tr_all = " ".join(t.lower() for t in tr_texts)
        # contract v3: the intent name in snake_case is a strong keyword -
        # a pure canonical handle (unique by construction, never spoken in
        # raw utterances, exempt from the action gate's all-hit rule via
        # its underscore). Raw-utterance routing still runs on the attested
        # name tokens below.
        snake = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", intent).lower()
        kws = [snake] + list(name_kws[intent])
        # strong keywords must be words the train split actually uses -
        # a name token that never occurs in speech ("creative", "work")
        # would strangle the strong-keyword rule for every utterance
        strong = [snake] + [t for t in name_kws[intent]
                            if t in tr_all]
        if not strong:
            strong = [t for t in kws if len(t) >= 4][:2] or list(kws[:1])
        for t in distinctive_tokens(tr_texts):
            if len(kws) >= 14:
                break
            if t not in kws and t not in used_kws:
                kws.append(t)
                used_kws.add(t)
        if not kws:
            continue
        pref = re.sub(r"(?<=[a-z])(?=[A-Z])", "", intent)[:4].lower()
        while pref in _used_prefs:
            pref = pref[:3] + str(len(_used_prefs))
        _used_prefs.add(pref)
        # derive fields from the TRAIN slots actually present
        fields = {}
        slot_types = set()
        for u in tr:
            for seg in u["data"]:
                if "entity" in seg:
                    slot_types.add(seg["entity"])
        for st in sorted(slot_types):
            f = field_of(st)
            if f and f.startswith("number@"):
                # anchored numbers stay anchored ("rating 4")
                fields[st] = f
            else:
                # contract v3: every string slot is an anchored value
                # field ("value@track" parses "track {value}") so decoder
                # canonicals can carry every slot; the old title/rest
                # fields stay too (raw utterances still catch noun and
                # copula values through them). Anchors lowercase -
                # registration requires it, _anchored matches
                # case-insensitively. The old grammar alone capped string
                # slots at two (the measured args 1.1% ceiling).
                fields[st] = "value@" + st.lower()
        if "title" not in fields and "rest" not in fields:
            fields["title"] = "keyword"
            fields["rest"] = "value"
        if not fields:
            fields = {"title": "keyword"}
        spec = {"name": snake, "keywords": kws,
                "strong_keywords": strong,
                "verbs": {"create": INTENT_VERBS[intent]},
                "archive": "snips_%s.json" % intent,
                "actions": ["create"], "fields": fields,
                # SNIPS slots are open-vocabulary identity values: an
                # utterance may name two cities or two tracks for one call
                # ("from Boston to New York"). Declaring them multi-valued
                # lets the engine keep every anchored value instead of
                # silently dropping all but the first.
                "multi_fields": [f for f, ft in fields.items() if "@" in ft],
                "id_prefix": pref,
                "nouns": {"specific": [], "generic": []}}
        r = ctl.register_tool(spec)
        if r.get("status") == "done":
            tools[intent] = spec
        for u in va:
            text, slots = utt_and_slots(u)
            golds.append((intent, text, slots))

    # grammar-constrained decode (REBAR_CONSTRAIN=1): export spec
    # descriptors for the bench FSM. Name is the snake_case intent (the
    # canonical handle, not the registered camelCase name), handle via
    # extract_data's own _route_handle - byte-identical to the training
    # canonical prefix.
    if os.environ.get("REBAR_CONSTRAIN") == "1":
        _desc = [{"verb": _ed.INTENT_VERBS[k][0],
                  "name": re.sub(r"(?<=[a-z])(?=[A-Z])", "_", k).lower(),
                  "handle": _ed._route_handle(tools[k], 4),
                  "anchors": {f: ft.split("@", 1)[1]
                              for f, ft in tools[k]["fields"].items()
                              if "@" in ft}}
                 for k in tools]
        _gpath = os.path.join(WORK, "grammar.json")
        with open(_gpath, "w") as fh:
            json.dump({"bench": _desc}, fh)
        os.environ["REBAR_GRAMMAR_TEMPLATES"] = _gpath
        print("grammar specs: %d" % len(_desc))

    total = route_ok = act_ok = args_ok = args_exact_ok = 0
    act_exec = act_prop = 0
    prov = _bm.make_provenance()
    ladder = {"no_route": 0, "wrong_route": 0, "no_action": 0,
              "wrong_action": 0, "wrong_args": 0}
    slot_hit = Counter()
    slot_miss = Counter()
    for intent, text, slots in golds:
        total += 1
        r = ctl.handle(text)
        _bm.add_provenance(prov, r)
        if r.get("status") == "pending_confirm":
            # the confirm gate is doctrine; the proposal IS the
            # measurement. capture it, then drain so the next
            # utterance starts clean
            r = dict(r)
            r["changes"] = (ctl.pending or {}).get("changes") or {}
            ctl.handle("wait")
        if r.get("tool") != tools[intent]["name"]:
            ladder["wrong_route" if r.get("tool") else "no_route"] += 1
            continue
        route_ok += 1
        st = r.get("status")
        if not (st == "done" and r.get("action") == "create") \
                and st != "pending_confirm":
            ladder["no_action" if (st == "abstain"
                                   and r.get("reason") == "no_action")
                   else "wrong_action"] += 1
            continue
        act_ok += 1
        if st == "pending_confirm":
            act_prop += 1
        elif st == "done" and r.get("action") == "create":
            act_exec += 1
        rec = (r.get("changes") if st == "pending_confirm"
               else r.get("record")) or {}
        got_vals = [str(v).strip().lower() for v in rec.values()
                    if isinstance(v, str)]
        got_nums = [v for v in rec.values() if isinstance(v, (int, float))]
        ok = True
        exact_ok = True
        for st_type, val in slots.items():
            f = field_of(st_type)
            v = val.strip().lower()
            if f is None:
                ok = False
                exact_ok = False
                slot_miss[st_type] += 1
                continue
            exact, substring = slot_matches(
                f, v, got_vals, got_nums)
            if substring:
                slot_hit[st_type] += 1
            else:
                ok = False
                slot_miss[st_type] += 1
            if not exact:
                exact_ok = False
        if ok:
            args_ok += 1
        else:
            ladder["wrong_args"] += 1
        if exact_ok:
            args_exact_ok += 1

    print("registered=%d/%d" % (len(tools), len(INTENT_VERBS)))
    print("LADDER route:   %d/%d = %.1f%%"
          % (route_ok, total, 100.0 * route_ok / max(1, total)))
    print("LADDER action: %d/%d = %.1f%%"
          % (act_ok, total, 100.0 * act_ok / max(1, total)))
    print("LADDER args:   %d/%d = %.1f%%"
          % (args_ok, total, 100.0 * args_ok / max(1, total)))
    print("ACTION split: executed %d/%d, proposals %d/%d"
          % (act_exec, total, act_prop, total))
    print("ARGS exact:   %d/%d = %.1f%%"
          % (args_exact_ok, total, 100.0 * args_exact_ok / max(1, total)))
    _m = _bm.ladder(route_ok, act_ok, args_ok, total)
    _m["executed"] = _bm.score(act_exec, total)
    _m["proposed"] = _bm.score(act_prop, total)
    _m["args_exact"] = _bm.score(args_exact_ok, total)
    print("CONDITIONAL action|route=%s args|action=%s args|route=%s"
          % tuple("%.1f%%" % (100.0 * _m["conditional"][k])
                  if _m["conditional"][k] is not None else "n/a"
                  for k in ("action_given_route", "args_given_action",
                            "args_given_route")))
    print("ladder detail: %s" % ladder)
    print("slot hits: %s" % dict(slot_hit.most_common(10)))
    print("slot misses: %s" % dict(slot_miss.most_common(10)))
    _out = os.environ.get("SNIPS_JSON")
    if _out:
        with open(_out, "w") as fh:
            json.dump({"registered": len(tools), "n": total,
                       "route": [route_ok, total],
                       "action": [act_ok, total],
                       "args": [args_ok, total],
                       "ladder": ladder, "metrics": _m,
                       "provenance": _bm.provenance_summary(prov)}, fh)
    print("SNIPS-RUN-DONE")


if __name__ == "__main__":
    main()
