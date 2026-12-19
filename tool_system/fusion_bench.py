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


def clear_env():
    for name in (fc.ENV, fc.BUDGET_ENV, fd.HOPS_ENV, fd.STRICT_ENV):
        os.environ.pop(name, None)


def decoder_ready():
    try:
        from organ import decoder
        return decoder.backend() == "rust" and decoder.runnable()
    except Exception as exc:                        # noqa: BLE001 - benchmark
        return "no Rust decoder: %s" % exc


# --------------------------------------------------------------------- QA
FILL = {"a": "milk", "n": "42", "b": "groceries", "p": "Iris",
        "d": "2026-12-15", "t": "14:30", "m": "ibuprofen", "bk": "emma",
        "c": "wifi", "v": "net7",
        # the code lane's own slots (CODE_CANONICALS)
        "path": "src/roles.py", "name": "audit_cmd"}
_QA_UNFILLED = set()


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
        missing = tuple(n for n in names if n not in FILL)
        if missing:
            # A template with no fixture value is a gap in this benchmark,
            # not a crash: report it once and measure the rest.
            if missing not in _QA_UNFILLED:
                _QA_UNFILLED.add(missing)
                print("  QA: skipping a template with no fixture value: %s"
                      % ", ".join(missing))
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

        def retrieve(query, spent, _key=bridge_key):
            if values[_key].lower() in query.lower() \
                    and not (set(second.sources()) & set(spent)):
                return second
            return None

        # the joint arm is the same decode with the per-hop path on: each hop
        # reads the context grown so far, and the grammar is re-narrowed.
        arm_env((modes + ",hops") if modes else "hops")
        joint = decode_prompt(prompt, templates=templates, fused=first,
                              retrieve=retrieve, max_hops=2)
        joint_ok += joint.strip().lower() == canon.strip().lower()
    return (ok, joint_ok, len(items), lat)


# ------------------------------------------------------- synthetic multi-hop
PEOPLE = ("Ana", "Ben", "Cara", "Dan", "Eve", "Finn", "Gus", "Hana",
          "Ivo", "Jo", "Kai", "Lena")
ORGS = ("Acme", "Borealis", "Cipher", "Dune", "Ember", "Fathom", "Grove",
        "Harbor", "Iron", "Juniper", "Kelpie", "Lumen")
CITIES = ("Lisbon", "Oslo", "Quito", "Riga", "Sofia", "Tunis", "Ulm",
          "Vienna", "Warsaw", "Xian", "Yerevan", "Zurich")
COUNTRIES = ("Portugal", "Norway", "Ecuador", "Latvia", "Bulgaria", "Tunisia",
             "Germany", "Austria", "Poland", "China", "Armenia", "Switzerland")


def doc_item(text, source):
    from core_py.reason_context import ContextItem
    return ContextItem(source_id=source, kind="document", text=text,
                       owner="bench")


def multihop_cases(n):
    """(question, items, gold source ids, final answer) per chain.

    Each chain is three linked facts in separate documents plus a distractor
    that shares the org name, so a hop that does not bridge re-reads a spent
    source or the distractor instead of the next link.
    """
    out = []
    for i in range(n):
        # The name tables are shorter than a large --limit; cycle them
        # instead of indexing past the end (the chain is still distinct
        person, org = PEOPLE[i % len(PEOPLE)], ORGS[i % len(ORGS)]
        city, country = CITIES[i % len(CITIES)], COUNTRIES[i % len(COUNTRIES)]
        items = [
            doc_item("%s works at %s." % (person, org), "doc:%d:0" % i),
            doc_item("%s is headquartered in %s." % (org, city),
                     "doc:%d:1" % i),
            doc_item("%s is a city in %s." % (city, country), "doc:%d:2" % i),
            doc_item("%s has an office in %s."
                     % (org, CITIES[(i + 1) % len(CITIES)]),
                     "doc:%d:x" % i),
        ]
        out.append(("where does %s work" % person, items,
                    ("doc:%d:0" % i, "doc:%d:1" % i, "doc:%d:2" % i), country))
    return out


def _reader(ctx):
    """A deterministic proposal: the newest grounded value in the context."""
    for f in ctx.fields:
        if f.kind != "state" and f.grounded():
            return f.value
    return ""


def run_multihop(limit=0):
    """Chain recall and answer for the one-shot, grammar and joint arms.

    Recall is the fraction of the chain's gold sources the final context
    holds (evidence union); answer is whether the deterministic reader's
    proposal names the final entity. The reader stands in for the decoder so
    the numbers measure the retrieval chain itself, not one checkpoint draw.
    """
    from core_py import reason_context as rc
    cases = multihop_cases(limit or 4)
    rows = {}
    for arm in ("baseline", "grammar", "joint"):
        recall, answer = [], []
        for q, items, gold, final in cases:
            arm_env("" if arm == "baseline" else
                    ("grammar" if arm == "grammar" else "hops,grammar"))
            env = rc.select(q, items, user="bench")
            ctx0 = fc.from_envelope(env, user="bench", query=q)
            if arm == "joint":
                def retrieve(query, spent, _items=items):
                    kept = [i for i in _items
                            if i.source_id not in set(spent)]
                    if not kept:
                        return None
                    env = rc.select(query, kept, user="bench")
                    return fc.from_envelope(env, user="bench",
                                            query=query) or None
                proposals, final_ctx = fd.decode_chain(
                    _reader, ctx0, retrieve, max_hops=3)
                got = proposals[-1] if proposals else ""
            else:
                final_ctx = ctx0
                got = _reader(final_ctx)
            recall.append(len(set(final_ctx.sources()) & set(gold))
                          / float(len(gold)))
            answer.append(1.0 if final.lower() in str(got).lower() else 0.0)
        rows[arm] = {"n": len(cases),
                     "recall": sum(recall) / max(1, len(recall)),
                     "answer": sum(answer) / max(1, len(answer))}
    clear_env()
    return rows


# --------------------------------------------------------------------- LME
def heldout(qid):
    import hashlib
    return int(hashlib.sha1(str(qid).encode("utf-8")).hexdigest(), 16) % 5 == 0


def lme_items(limit, split="heldout"):
    if not os.path.exists(LME_DATA):
        return None, "no LongMemEval data at %s" % LME_DATA
    with open(LME_DATA, encoding="utf-8") as fh:
        cases = list(json.load(fh))
    if split == "heldout":
        cases = [q for q in cases if heldout(q.get("question_id"))]
    return (cases[:limit] if limit else cases), None


def lme_arm(cases):
    """Context-layer LME: gold survival and answer-session recall per arm.

    ``facts``/``fused`` encode the answer sessions only (the old comparison);
    ``base`` and ``joint`` select over every haystack session with the real
    reason-context kernel - one shot vs the per-hop chain - and report how
    many answer sessions reached the final context and whether the gold answer
    survived it. No decoder and no judge: this measures retrieval, not prose.
    """
    from core_py import reason_context as rc
    base_hit, equal_hit, fused_hit = 0, 0, 0
    one_recall, hop_recall, one_hit, hop_hit = 0, 0, 0, 0
    base_bytes, equal_bytes, fused_bytes, lat = [], [], [], []
    hops = []
    used = 0
    for case in cases:
        want = set(case.get("answer_session_ids") or ())
        ids = case.get("haystack_session_ids") or []
        items, all_items = [], []
        for si, session in enumerate(case.get("haystack_sessions") or []):
            sid = ids[si] if si < len(ids) else "s%d" % si
            for ti, turn in enumerate(session or []):
                text = str(turn.get("content") or "")
                if not text:
                    continue
                row = rc.ContextItem(
                    source_id="%s:%d" % (sid, ti), kind="document",
                    text=text, owner="bench")
                all_items.append(row)
                if not want or sid in want:
                    items.append(row)
        if not items or not all_items:
            continue
        used += 1
        question = case.get("question") or ""
        env = rc.ContextEnvelope(query=question, items=items, budget=1200)
        started = time.perf_counter()
        line = rc.facts_line(env)
        equal = rc.facts_line(env, max_chars=fc.budget())
        fused = fc.from_envelope(env, user="bench", query=question)
        # the same question over the whole haystack: one-shot vs per-hop
        one_ctx = fc.from_envelope(
            rc.select(question, all_items, user="bench"),
            user="bench", query=question)

        def retrieve(query, spent, _items=all_items):
            kept = [i for i in _items if i.source_id not in set(spent)]
            if not kept:
                return None
            return fc.from_envelope(
                rc.select(query, kept, user="bench"),
                user="bench", query=query) or None

        os.environ[fc.ENV] = "hops,grammar"
        _props, joint_ctx = fd.decode_chain(_reader, one_ctx, retrieve,
                                           max_hops=2)
        clear_env()
        lat.append((time.perf_counter() - started) * 1000.0)
        hops.append(len(joint_ctx.verification.get("verdicts") or ()))
        gold = str(case.get("answer") or "").strip().lower()
        if gold:
            base_hit += gold in line.lower()
            equal_hit += gold in equal.lower()
            fused_hit += gold in fused.prefix_text().lower()
            one_hit += gold in one_ctx.prefix_text().lower()
            hop_hit += gold in joint_ctx.prefix_text().lower()
            base_bytes.append(len(line))
            equal_bytes.append(len(equal))
            fused_bytes.append(len(fused.prefix_text()))
        nwant = max(1, len(want))
        one_recall += len({src.split(":")[0] for src in one_ctx.sources()}
                          & want) / float(nwant)
        hop_recall += len({src.split(":")[0] for src in joint_ctx.sources()}
                          & want) / float(nwant)
    n = max(1, used)
    return {"n": used, "base_hit": base_hit, "equal_hit": equal_hit,
            "fused_hit": fused_hit, "one_hit": one_hit, "hop_hit": hop_hit,
            "one_recall": one_recall / n, "hop_recall": hop_recall / n,
            "hops": sum(hops) / n,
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
                    help="REBAR_FUSION values to compare ('' is the mandatory "
                         "core grammar,trace, no longer an un-fused baseline)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap items per section (0 = all)")
    ap.add_argument("--skip", default="",
                    help="comma list: multihop,reasoning,qa,lme,regression")
    ap.add_argument("--lme-split", default="heldout",
                    choices=("heldout", "all"),
                    help="LME rows to measure: the stable 20%% held-out split "
                         "or every row (default heldout)")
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
                      % (modes or "core", ok, n, med, p95))

    if "reasoning" not in skip:
        print("\nREASONING (multi-slot composition, EM)")
        if ready is not True:
            print("  SKIP %s" % ready)
        else:
            for modes in args.modes:
                one, joint, n, lat = run_reasoning(modes, args.limit)
                med, p95 = stats(lat)
                print("  %-30s one-shot %d/%d  joint %d/%d  median %6.1f ms"
                      % (modes or "core", one, n, joint, n, med))

    if "multihop" not in skip:
        print("\nSYNTHETIC MULTI-HOP (retrieval chain, deterministic reader)")
        try:
            got = run_multihop(args.limit)
        except Exception as exc:                    # noqa: BLE001 - benchmark
            print("  SKIP %s" % exc)
        else:
            for arm, row in got.items():
                print("  %-30s recall %.3f  answer %.3f  (%d chains)"
                      % (arm, row["recall"], row["answer"], row["n"]))

    if "lme" not in skip:
        print("\nLME (oracle, %s; context layer)"
              % ("all rows" if args.lme_split == "all"
                 else "held-out split"))
        cases, why = lme_items(args.limit, args.lme_split)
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
                print("  %-30s answer-session recall %.3f  gold kept %.3f"
                      % ("one-shot", got["one_recall"], got["one_hit"] / n))
                print("  %-30s answer-session recall %.3f  gold kept %.3f  "
                      "(%.1f hops/chain)"
                      % ("joint (per-hop)", got["hop_recall"],
                         got["hop_hit"] / n, got["hops"]))

    if "regression" not in skip:
        print("\nREGRESSION (existing suites, unmodified)")
        for name, verdict, note in run_regression(REGRESSION):
            print("  %-38s %-7s %s" % (name, verdict, note))

    print("\npeak RSS %.0f MB" % rss_mb())
    return 0


if __name__ == "__main__":
    sys.exit(main())
