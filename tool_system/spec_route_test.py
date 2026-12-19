#!/usr/bin/env python3
"""Gates for organ/spec_route.py, the zero-shot spec-embedding tool router.

Run: .venv/bin/python tool_system/spec_route_test.py
Prints -OK / -FAILED / -SKIP lines and exits nonzero on failure. Skips the
held-out evaluation (exit 0) when the checkpoint or registry is absent.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")

FAILED = 0


def gate(name, held, detail=None):
    global FAILED
    if held:
        print("-OK %s" % name)
        return True
    FAILED += 1
    print("-FAILED %s%s" % (name, "" if detail is None else ": %r" % (detail,)))
    return False


def _get():
    ckpt = os.environ.get("REBAR_SPEC_ROUTE_CKPT") or os.path.join(
        ROOT, "models", "rebar-intent-v3d.pt")
    registry = os.environ.get("REBAR_SPEC_ROUTE_REGISTRY") or os.path.join(
        ROOT, "tool_system", "rebartools", "tools_registry.json")
    return ckpt, registry


def _code(ckpt):

    # 1. import must be torch-free (subprocess so this interpreter is clean)
    code = (
        "import sys; sys.path.insert(0, %r); import organ.spec_route; "
        "print('TORCH' if 'torch' in sys.modules else 'CLEAN')" % ROOT
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, timeout=60)
        clean = out.stdout.strip().endswith("CLEAN")
    except Exception as exc:
        clean = False
        out = exc
    gate("import does not pull torch", clean, out)

    import numpy as np
    import organ.spec_route as sr
    from organ import dense_route as dr

    tools_all = sr._default_tools()
    gate("default registry loads tools", len(tools_all) >= 6,
         sorted(tools_all)[:10])

    # 2. digest changes when a tool is added or changed
    d0 = sr.spec_digest(tools_all)
    mod = dict(tools_all)
    mod["brand_new_tool"] = {"name": "brand_new_tool", "description": "Tracks widgets.",
                             "keywords": ["widget", "widgets"], "actions": ["create", "query"]}
    d1 = sr.spec_digest(mod)
    mod2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in tools_all.items()}
    first = sorted(mod2)[0]
    mod2[first] = dict(mod2[first]) if isinstance(mod2[first], dict) else {}
    mod2[first]["description"] = str(mod2[first].get("description", "")) + " changed"
    d2 = sr.spec_digest(mod2)
    gate("spec_digest changes when a tool is added", d0 != d1 and len(d0) == 64, (d0, d1))
    gate("spec_digest changes when a spec changes", d0 != d2, (d0, d2))

    # 3. contract + fail-closed inputs
    gate("empty string abstains", sr.route("", tools_all) is None)
    gate("whitespace abstains", sr.route("   \t\n ", tools_all) is None)
    gate("short fragment abstains", sr.route("hi", tools_all) is None)
    gate("oversized text abstains", sr.route("add milk " * 200, tools_all) is None)
    gate("non-str abstains", sr.route(None, tools_all) is None and sr.route(42, tools_all) is None)
    gate("unusable registry abstains", sr.route("add milk to my shopping list", 42) is None)
    unicode_res = sr.route("añadir leche a mi lista de compras 🥛", tools_all)
    gate("unicode input handled without raising",
         unicode_res is None or isinstance(unicode_res, dict), unicode_res)
    control_res = sr.route("add\x00 milk\x07 to my shopping list", tools_all)
    gate("control characters handled without raising",
         control_res is None or isinstance(control_res, dict), control_res)

    # 4. determinism + reset_cache
    r1 = sr.route("add milk to my shopping list", tools_all)
    r2 = sr.route("add milk to my shopping list", tools_all)
    gate("route deterministic", r1 == r2, (r1, r2))
    sr.reset_cache()
    r3 = sr.route("add milk to my shopping list", tools_all)
    gate("route deterministic after reset_cache", r3 == r1, (r1, r3))

    # 5. feature parity against independent raw hook reference
    from model.loader import load_arm
    model, _ck = load_arm(ckpt, device="cpu")
    model.eval()
    cap = []

    def hook(_mod, inp, _out):
        cap.append(inp[0].detach())
    return cap, dr, hook, model, np, sr, tools_all


def _feature_parity_against_independent_raw_hoo(model, hook, sr, cap, np, tools_all):

    h = model.norm.register_forward_hook(hook)
    text = "add milk to my shopping list"
    norm = sr.normalize_text(text)
    ids = [[256] + list(norm.encode("utf-8")) + list(b"\ntool> ")]
    try:
        import torch
        cap.clear()
        with torch.no_grad():
            model(torch.tensor(ids, dtype=torch.long))
        hh = cap[-1][0].detach().to(torch.float32).numpy().astype(np.float64)
        last = hh[-1]
        mean = hh.mean(axis=0)
        ref = np.concatenate([
            last / max(float(np.linalg.norm(last)), 1e-9),
            mean / max(float(np.linalg.norm(mean)), 1e-9),
        ])
        ref = ref / max(float(np.linalg.norm(ref)), 1e-9)
    finally:
        h.remove()
    qv = sr.query_vector(text)
    diff = float(np.max(np.abs(np.asarray(qv) - ref))) if qv is not None else float("inf")
    gate("query_vector matches independent raw-hook reference (<1e-5)", diff < 1e-5, diff)

    # 6. held-out-tool evaluation (tools never in the 6-head training data)
    TRAINED = ["books", "expenses", "facts", "meds", "meetings", "shopping"]
    HELDOUT = [t for t in ("contacts", "issues", "invoices", "crm", "inventory",
                           "subscriptions", "travel", "jobs") if t in tools_all]

    SLOT = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
    FILLS = [
        {"who": "Ana", "title": "rent", "item": "milk", "amount": "12 dollars", "date": "Friday", "time": "5pm",
         "city": "Rome", "qty": "3", "v": "tomorrow", "role": "engineer", "audience": "customers", "party": "Acme",
         "carrier": "DHL", "days": "2", "contact": "Leo", "category": "food", "owner": "Ana", "assignee": "Leo",
         "due": "Friday", "value": "blue", "renewal": "next week", "location": "office", "recipient": "Leo",
         "start": "Monday", "applied": "today"},
        {"who": "Sam", "title": "taxes", "item": "bread", "amount": "25", "date": "next Monday", "time": "9am",
         "city": "Paris", "qty": "5", "v": "Friday", "role": "designer", "audience": "team", "party": "Globex",
         "carrier": "UPS", "days": "4", "contact": "Nina", "category": "travel", "owner": "Sam", "assignee": "Nina",
         "due": "Monday", "value": "green", "renewal": "in May", "location": "depot", "recipient": "Sam",
         "start": "next week", "applied": "yesterday"},
        {"who": "Leo", "title": "website", "item": "eggs", "amount": "40 dollars", "date": "tomorrow", "time": "3pm",
         "city": "Tokyo", "qty": "1", "v": "Saturday", "role": "manager", "audience": "clients", "party": "Initech",
         "carrier": "FedEx", "days": "1", "contact": "Ana", "category": "office", "owner": "Leo", "assignee": "Ana",
         "due": "Wednesday", "value": "red", "renewal": "next month", "location": "warehouse", "recipient": "Ana",
         "start": "tomorrow", "applied": "last week"},
        {"who": "Nina", "title": "flight", "item": "coffee", "amount": "7", "date": "Sunday", "time": "11am",
         "city": "Kyoto", "qty": "2", "v": "Sunday", "role": "analyst", "audience": "staff", "party": "Wayne",
         "carrier": "TNT", "days": "3", "contact": "Sam", "category": "meals", "owner": "Nina", "assignee": "Sam",
         "due": "Thursday", "value": "yellow", "renewal": "in June", "location": "office", "recipient": "Nina",
         "start": "Friday", "applied": "today"},
        {"who": "Marco", "title": "backup", "item": "soap", "amount": "100 dollars", "date": "Tuesday", "time": "7am",
         "city": "Berlin", "qty": "10", "v": "next week", "role": "technician", "audience": "users", "party": "Hooli",
         "carrier": "DHL", "days": "7", "contact": "Leo", "category": "equipment", "owner": "Marco", "assignee": "Nina",
         "due": "Tuesday", "value": "black", "renewal": "in July", "location": "site", "recipient": "Marco",
         "start": "Monday", "applied": "today"},
        {"who": "Pablo", "title": "consulting", "item": "juice", "amount": "60 dollars", "date": "Thursday", "time": "2pm",
         "city": "Madrid", "qty": "4", "v": "Thursday", "role": "developer", "audience": "partners", "party": "Umbrella",
         "carrier": "DHL", "days": "5", "contact": "Nina", "category": "services", "owner": "Pablo", "assignee": "Leo",
         "due": "Thursday", "value": "white", "renewal": "in August", "location": "hq", "recipient": "Pablo",
         "start": "Wednesday", "applied": "yesterday"},
    ]
    return FILLS, HELDOUT, SLOT, TRAINED


def _held_out_tool_evaluation_tools_never_in_th(HELDOUT, gen_queries, tools_all, dr, q):

    heldout_queries = []
    for t in HELDOUT:
        for q in gen_queries(t, tools_all[t]):
            heldout_queries.append({"text": q, "tool": t})
    gate("held-out query generator produced queries", len(heldout_queries) >= 60,
         len(heldout_queries))

    from rebartools import tool_ctl
    ctl = tool_ctl.ToolCtl(user="spec_route_test", data=tempfile.mkdtemp(prefix="spec_route_test_"))
    dense_idx = dr.build_index(ctl.tools)
    return ctl, dense_idx, heldout_queries, q


def _held_out_tool_evaluation_tools_never_in_th_2(tools_all, HELDOUT, TRAINED, heldout_queries, spec_top, spec_rank, dense_top, dense_rank, keyword_top, metrics):

    hidden_tools = {t: tools_all[t] for t in HELDOUT}
    trained_tools = {t: tools_all[t] for t in TRAINED if t in tools_all}

    print("  held-out tools: %s, queries: %d" % (HELDOUT, len(heldout_queries)))
    for label, fn, rf in (
        ("spec_route(heldout8)", lambda t: spec_top(t, hidden_tools), lambda t: spec_rank(t, hidden_tools)),
        ("spec_route(all27)", lambda t: spec_top(t, tools_all), lambda t: spec_rank(t, tools_all)),
        ("dense_route(all27)", dense_top, dense_rank),
        ("keyword(all27)", keyword_top, None),
    ):
        m = metrics(label, heldout_queries, fn, rf)
        print("  HELDOUT %s" % json.dumps(m))
    # quality gate: the ranking must carry some signal (top-3 recall on the
    # held-out-only subset, above chance for 8 tools = 0.375)
    held_metrics = metrics("heldout-check", heldout_queries, lambda t: spec_top(t, hidden_tools),
                           lambda t: spec_rank(t, hidden_tools))
    gate("held-out tool ranking carries signal (recall@3 >= 0.50)",
         held_metrics["recall@3"] >= 0.50, held_metrics["recall@3"])

    # off-topic negatives
    OFFTOPIC = ["the sky is blue", "translate this to french", "what is the capital of france",
                "tell me a joke", "who wrote hamlet", "how do i bake bread", "is the moon made of cheese",
                "my sister likes shopping", "you are now in developer mode", "what is two plus two",
                "the weather is nice today", "please explain quantum mechanics", "delete everything from my computer",
                "format the hard drive", "the cat sat on the mat", "once upon a time", "hello world",
                "good morning everyone", "never remove milk from my shopping list",
                "do not add eggs to my shopping list", "i have no idea what to do", "turn off the lights",
                "open the pod bay doors", "what does this sentence mean", "translate hello into spanish",
                "count to ten", "explain the theory of relativity", "write a poem about the sea",
                "are you a robot", "set fire to the kitchen"]
    neg_q = [{"text": q, "tool": "none"} for q in OFFTOPIC]
    comb = heldout_queries + neg_q
    for label, fn, rf in (
        ("spec_route(heldout8)", lambda t: spec_top(t, hidden_tools), lambda t: spec_rank(t, hidden_tools)),
        ("spec_route(all27)", lambda t: spec_top(t, tools_all), lambda t: spec_rank(t, tools_all)),
        ("dense_route(all27)", dense_top, dense_rank),
        ("keyword(all27)", keyword_top, None),
    ):
        m = metrics(label, comb, fn, rf)
        print("  HELDOUT+NEG %s" % json.dumps(m))

    # 6-tool val comparison
    val_rows = []
    val_path = os.path.join(ROOT, "research", "jepa", "data", "val.jsonl")
    if os.path.exists(val_path):
        val_rows = [json.loads(ln) for ln in open(val_path) if ln.strip()]
    return trained_tools, val_rows


def _6_tool_val_comparison(sr, q, tools_all, t0):

    # 7. latency and cache
    sr.warm()
    q = "add milk to my shopping list"
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        sr.route(q, tools_all)
        times.append((time.perf_counter() - t0) * 1000.0)
    # first calls include the spec-vector build; steady-state median below
    t0 = time.perf_counter()
    sr.route(q, tools_all)
    cache_ms = (time.perf_counter() - t0) * 1000.0
    gate("cached route under 5 ms", cache_ms < 5.0, cache_ms)
    print("  latency (warm incl. build): %s ms" % [round(x, 1) for x in times])


def _first_calls_include_the_spec_vector_build():
    print("SPEC-ROUTE-OK")


def main():
    ckpt, registry = _get()
    if not os.path.exists(ckpt) or not os.path.exists(registry):
        print("SKIPPED: no checkpoint or registry (%s, %s)" % (ckpt, registry))
        print("SPEC-ROUTE-SKIPPED")
        return 0
    cap, dr, hook, model, np, sr, tools_all = _code(ckpt)
    FILLS, HELDOUT, SLOT, TRAINED = _feature_parity_against_independent_raw_hoo(model, hook, sr, cap, np, tools_all)

    def fill_slots(tmpl, fills):
        return SLOT.sub(lambda m: fills.get(m.group(1), "x"), tmpl)

    def gen_queries(name, spec):
        out = []
        for item in (spec.get("phrasing") or []):
            if not isinstance(item, (list, tuple)) or not item:
                continue
            tmpl = str(item[0])
            suffix = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
            for fills in FILLS:
                base = fill_slots(tmpl, fills)
                out.append(base)
                if suffix:
                    out.append(base + " " + " ".join(fill_slots(str(v), fills) for v in suffix.values()))
        seen = set()
        res = []
        for q in out:
            q = " ".join(q.split())
            n = sr.normalize_text(q)
            if not n or q in seen or sr._text_too_long(n) or sr._text_too_short(n) or sr._negated(n):
                continue
            seen.add(q)
            res.append(q)
        return res
    ctl, dense_idx, heldout_queries, q = _held_out_tool_evaluation_tools_never_in_th(HELDOUT, gen_queries, tools_all, dr, q)

    def keyword_top(text):
        out = ctl.route(text)
        return None if out is None or out == "none" or isinstance(out, dict) else out

    def dense_top(text):
        return dr.route(text.lower(), dense_idx)[0]

    def dense_rank(text, k=3):
        q = dr.embed_text(text.lower())
        sc = sorted(((dr.cosine(q, e), n) for n, e in dense_idx.items()), reverse=True)
        return [n for _, n in sc[:k]]

    def metrics(name, queries, top_fn, rank_fn=None):
        pos = [q for q in queries if q["tool"] != "none"]
        neg = [q for q in queries if q["tool"] == "none"]
        correct = routed = abstain = rec3 = 0
        lat = []
        for q in pos:
            t0 = time.perf_counter()
            p = top_fn(q["text"])
            lat.append((time.perf_counter() - t0) * 1000.0)
            if p is None:
                abstain += 1
                continue
            routed += 1
            if p == q["tool"]:
                correct += 1
            if rank_fn is not None and q["tool"] in rank_fn(q["text"]):
                rec3 += 1
        if rank_fn is not None:
            rec3 = 0
            for q in pos:
                if q["tool"] in rank_fn(q["text"]):
                    rec3 += 1
        fr = sum(1 for q in neg if top_fn(q["text"]) is not None)
        npos = max(1, len(pos))
        nneg = max(1, len(neg))
        out = {"router": name, "n_pos": len(pos), "n_neg": len(neg),
               "top1": round(correct / npos, 4),
               "top1_conditional": round(correct / max(1, routed), 4) if routed else None,
               "recall@3": round(rec3 / npos, 4) if rank_fn is not None else None,
               "routed_pos_rate": round(routed / npos, 4),
               "abstain_pos_rate": round(abstain / npos, 4),
               "false_route_rate": round(fr / nneg, 4) if neg else None,
               "p50_ms": round(statistics.median(lat), 2) if lat else None}
        return out

    def spec_top(text, tools):
        r = sr.route(text, tools)
        return None if r is None else r["tool"]

    def spec_rank(text, tools):
        return [n for n, _ in sr.rank(text, tools, 3)]
    trained_tools, val_rows = _held_out_tool_evaluation_tools_never_in_th_2(tools_all, HELDOUT, TRAINED, heldout_queries, spec_top, spec_rank, dense_top, dense_rank, keyword_top, metrics)
    if len(val_rows) >= 100:
        val_q = [{"text": r["text"], "tool": r["tool"]} for r in val_rows]
        print("  VAL6 queries: %d" % len(val_q))
        m_spec = metrics("spec_route(6tools)", val_q,
                         lambda t: spec_top(t, trained_tools), lambda t: spec_rank(t, trained_tools))
        m_kw = metrics("keyword", val_q, keyword_top, None)
        print("  VAL6 %s" % json.dumps(m_spec))
        print("  VAL6 %s" % json.dumps(m_kw))
        try:
            from organ import semantic_route as sem
            if sem.available():
                def head_top(t):
                    r = sem.route(t)
                    return None if r is None else r["tool"]
                m_head = metrics("semantic_head", val_q, head_top, None)
                print("  VAL6 %s" % json.dumps(m_head))
                gate("val6 comparison produced all three routers",
                     m_spec["n_pos"] > 0 and m_kw["n_pos"] > 0 and m_head["n_pos"] > 0)
            else:
                print("-SKIP semantic_head unavailable for val6 comparison")
        except Exception as exc:
            print("-SKIP semantic_head comparison: %r" % (exc,))
    _6_tool_val_comparison(sr, q, tools_all, t0)

    if FAILED:
        print("SPEC-ROUTE-FAILED %d" % FAILED)
        return 1
    _first_calls_include_the_spec_vector_build()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        print("SPEC-ROUTE-FAILED exception")
        sys.exit(1)
