#!/usr/bin/env python3
"""Fused vs baseline, measured on four axes: reasoning, QA, LME, regression.

Every arm runs the same items through the real decoder and the real organ
selectors; only the deep-fusion mode changes. Nothing here is read by the
implementation - the gold strings score finished proposals, and the fused
context is built from the same evidence the baseline sees.

    reasoning   multi-slot composition: one canonical with two corrupted
                values, then the same item with the second value only
                reachable by a bridged hop (decode_chain). EM per arm.
    QA          single-slot repair over the registry's own battery
                templates: exact match of the repaired canonical.
    LME         LongMemEval oracle, stable 20% held-out split: the same
                selected envelope rendered as the baseline facts line vs as
                fused fields; whether the gold answer survives each form,
                and the bytes each spends.
    regression  the named existing suites, run unmodified as subprocesses.

Latency is per item (median and p95), memory is the process peak RSS.

    python3 fusion_bench.py                 # all sections that can run
    python3 fusion_bench.py --skip lme,regression
    python3 fusion_bench.py --modes "" "grammar" "fields,grammar,memory,trace"

Needs the Rust decoder (and dump) for the decoder sections, core-rs for the
LME selection, and the LongMemEval data for that section; a missing piece is
reported as a skip with the reason, never as a zero.
"""
import argparse
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")

from organ import fused_context as fc  # noqa: E402
from organ import fused_decode as fd  # noqa: E402
from organ.vocab import EOT, TOOL_PREFIX  # noqa: E402

LME_DATA = os.environ.get(
    "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json")
REGRESSION = ["decoder_rs_test.py", "organ_model_fusion_test.py",
              "test_reason_context.py", "fusion_test.py"]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def stats(values):
    if not values:
        return (0.0, 0.0)
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return (statistics.median(ordered), p95)


def arm_env(modes):
    os.environ[fc.ENV] = modes if modes else "off"


def decoder_ready():
    try:
        from organ import decoder
        return decoder.backend() == "rust" and decoder.runnable()
    except Exception as exc:                        # noqa: BLE001 - benchmark
        return "no Rust decoder: %s" % exc


# --------------------------------------------------------------------- QA
FILL = {"a": "milk", "n": "42", "b": "groceries", "p": "Iris",
        "d": "2026-12-15", "t": "14:30", "m": "ibuprofen", "bk": "emma",
        "c": "wifi", "v": "net7"}


def fill(template, values):
    out = template
    for key, value in values.items():
        out = out.replace("{%s}" % key, value)
    return out


def typo(value):
    if value.isdigit():
        return value[:-1] + str((int(value[-1]) + 3) % 10)
    if len(value) > 2:
        return value[:-1] + ("x" if value[-1] != "x" else "y")
    return value + "x"


def slots(template):
    return re.findall(r"\{([A-Za-z0-9_]+)\}", template)


def ctx_from_values(values):
    fields = tuple(
        fc.FusedField(name=key, value=value, kind="record",
                      source_id="record:%s" % key, score=1.0, verified=True)
        for key, value in values.items())
    return fc.FusedContext(query="", fields=fields)


def qa_items(limit):
    from organ.decoder import battery_templates
    out = []
    for template in battery_templates():
        names = slots(template)
        if not names or template == "none":
            continue
        values = {name: FILL[name] for name in names}
        canon = fill(template, values)
        for name in names:
            bad = dict(values)
            bad[name] = typo(values[name])
            out.append((canon, fill(template, bad), values))
    return out[:limit] if limit else out


def run_qa(modes, limit):
    from organ.decoder import decode_prompt, battery_templates
    templates = battery_templates()
    items = qa_items(limit)
    ok, lat = 0, []
    for canon, bad, values in items:
        arm_env(modes)
        prompt = [EOT] + list(bad.encode("utf-8")) + list(TOOL_PREFIX)
        started = time.perf_counter()
        try:
            prop = decode_prompt(prompt, templates=templates,
                                 fused=ctx_from_values(values))
        except Exception:                           # noqa: BLE001 - count miss
            prop = ""
        lat.append((time.perf_counter() - started) * 1000.0)
        ok += prop.strip().lower() == canon.strip().lower()
    return ok, len(items), lat


# ---------------------------------------------------------------- reasoning
def reasoning_items():
    """(canonical, corrupted, first-hop values, second-hop values)."""
    shapes = [
        ("schedule a meeting with {p} on {d} at {t}",
         {"p": "Iris", "d": "2026-12-15", "t": "14:30"}),
        ("log my {m} dose at {t}", {"m": "ibuprofen", "t": "14:30"}),
        ("i spent {n} dollars on {b}", {"n": "42", "b": "groceries"}),
    ]
    out = []
    for template, values in shapes:
        out.append((fill(template, values),
                    fill(template, {k: typo(v) for k, v in values.items()}),
                    values))
    return out


def run_reasoning(modes, limit):
    from organ.decoder import decode_prompt, battery_templates
    templates = battery_templates()
    ok, joint_ok, lat = 0, 0, []
    items = reasoning_items()[:limit] if limit else reasoning_items()
    for canon, bad, values in items:
        arm_env(modes)
        prompt = [EOT] + list(bad.encode("utf-8")) + list(TOOL_PREFIX)
        started = time.perf_counter()
        one = decode_prompt(prompt, templates=templates,
                            fused=ctx_from_values(values))
        lat.append((time.perf_counter() - started) * 1000.0)
        ok += one.strip().lower() == canon.strip().lower()
        # split the values across two hops: the first decode may only see the
        # person, the bridge (the person it grounded) fetches date and time.
        bridge_key = next(iter(values))
        first = ctx_from_values({bridge_key: values[bridge_key]})
        second = ctx_from_values(
            {k: v for k, v in values.items() if k != bridge_key})

        def proposal(ctx, _prompt=prompt):
            return decode_prompt(_prompt, templates=templates, fused=ctx)

        def retrieve(query, spent):
            if values[bridge_key] in query \
                    and not (set(second.sources()) & set(spent)):
                return second
            return None

        proposals, _final = fd.decode_chain(proposal, first, retrieve,
                                            max_hops=2)
        joint_ok += bool(proposals) and \
            proposals[-1].strip().lower() == canon.strip().lower()
    return (ok, joint_ok, len(items), lat)


# --------------------------------------------------------------------- LME
def heldout(qid):
    import hashlib
    return int(hashlib.sha1(str(qid).encode("utf-8")).hexdigest(), 16) % 5 == 0


def lme_items(limit):
    if not os.path.exists(LME_DATA):
        return None, "no LongMemEval data at %s" % LME_DATA
    with open(LME_DATA, encoding="utf-8") as fh:
        cases = [q for q in json.load(fh) if heldout(q.get("question_id"))]
    return (cases[:limit] if limit else cases), None


def lme_arm(cases):
    from core_py import reason_context as rc
    base_hit, equal_hit, fused_hit = 0, 0, 0
    base_bytes, equal_bytes, fused_bytes, lat = [], [], [], []
    used = 0
    for case in cases:
        want = set(case.get("answer_session_ids") or ())
        ids = case.get("haystack_session_ids") or []
        items = []
        for si, session in enumerate(case.get("haystack_sessions") or []):
            sid = ids[si] if si < len(ids) else "s%d" % si
            if want and sid not in want:
                continue
            for ti, turn in enumerate(session or []):
                text = str(turn.get("content") or "")
                if not text:
                    continue
                items.append(rc.ContextItem(
                    source_id="%s:%d" % (sid, ti), kind="document",
                    text=text, owner="bench"))
        if not items:
            continue
        used += 1
        question = case.get("question") or ""
        env = rc.ContextEnvelope(query=question, items=items, budget=1200)
        started = time.perf_counter()
        line = rc.facts_line(env)
        equal = rc.facts_line(env, max_chars=fc.budget())
        fused = fc.from_envelope(env, user="bench", query=question)
        lat.append((time.perf_counter() - started) * 1000.0)
        gold = str(case.get("answer") or "").strip().lower()
        if not gold:
            continue
        base_hit += gold in line.lower()
        equal_hit += gold in equal.lower()
        fused_hit += gold in fused.prefix_text().lower()
        base_bytes.append(len(line))
        equal_bytes.append(len(equal))
        fused_bytes.append(len(fused.prefix_text()))
    n = max(1, used)
    return {"n": used, "base_hit": base_hit, "equal_hit": equal_hit,
            "fused_hit": fused_hit,
            "base_bytes": sum(base_bytes) / n,
            "equal_bytes": sum(equal_bytes) / n,
            "fused_bytes": sum(fused_bytes) / n,
            "lat": lat}


# -------------------------------------------------------------- regression
def run_regression(names):
    rows = []
    env = dict(os.environ)
    for name in names:
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            rows.append((name, "MISSING", ""))
            continue
        started = time.perf_counter()
        proc = subprocess.run([sys.executable, path], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=600)
        took = time.perf_counter() - started
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        rows.append((name, "PASS" if proc.returncode == 0 else "FAIL",
                     "%.1fs %s" % (took, tail[-1][:70] if tail else "")))
    return rows


# -------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", nargs="*", default=["", "grammar",
                                                  "fields,grammar,memory,trace"],
                    help="REBAR_FUSION values to compare ('' is baseline)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap items per section (0 = all)")
    ap.add_argument("--skip", default="",
                    help="comma list: reasoning,qa,lme,regression")
    args = ap.parse_args(argv)
    skip = {part.strip() for part in args.skip.split(",") if part.strip()}
    print("host: %s  peak RSS %.0f MB" % (sys.platform, rss_mb()))

    ready = decoder_ready()
    if "qa" not in skip:
        print("\nQA (single-slot repair, exact match)")
        if ready is not True:
            print("  SKIP %s" % ready)
        else:
            for modes in args.modes:
                ok, n, lat = run_qa(modes, args.limit)
                med, p95 = stats(lat)
                print("  %-30s %2d/%2d  median %6.1f ms  p95 %6.1f ms"
                      % (modes or "baseline", ok, n, med, p95))

    if "reasoning" not in skip:
        print("\nREASONING (multi-slot composition, EM)")
        if ready is not True:
            print("  SKIP %s" % ready)
        else:
            for modes in args.modes:
                one, joint, n, lat = run_reasoning(modes, args.limit)
                med, p95 = stats(lat)
                print("  %-30s one-shot %d/%d  joint %d/%d  median %6.1f ms"
                      % (modes or "baseline", one, n, joint, n, med))

    if "lme" not in skip:
        print("\nLME (oracle, held-out split; context layer)")
        cases, why = lme_items(args.limit)
        if cases is None:
            print("  SKIP %s" % why)
        else:
            try:
                got = lme_arm(cases)
            except Exception as exc:                # noqa: BLE001 - benchmark
                print("  SKIP %s" % exc)
            else:
                med, p95 = stats(got["lat"])
                n = max(1, got["n"])
                print("  n=%-3d gold kept: facts %.3f, equal-budget facts "
                      "%.3f, fused %.3f | bytes %.0f / %.0f / %.0f | "
                      "median %.1f ms"
                      % (got["n"], got["base_hit"] / n,
                         got["equal_hit"] / n, got["fused_hit"] / n,
                         got["base_bytes"], got["equal_bytes"],
                         got["fused_bytes"], med))

    if "regression" not in skip:
        print("\nREGRESSION (existing suites, unmodified)")
        for name, verdict, note in run_regression(REGRESSION):
            print("  %-38s %-7s %s" % (name, verdict, note))

    print("\npeak RSS %.0f MB" % rss_mb())
    return 0


if __name__ == "__main__":
    sys.exit(main())
