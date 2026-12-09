#!/usr/bin/env python3
"""What the pointer reads, on the rows where every trained checkpoint read nothing.

This measures the path item 19 asked for, not a model: the template is taken from the
gold target so the value is the only thing under test, and the value has to come out of
the document through `tool_system/spanselect.py`. That is the honest upper bound of the
pointer - a wrong template would lose rows this instrument never charges for - and it is
the number that matters, because the same 400 rows through five checkpoints and two
training levers produced 0 of 177 on the column where a constant template cannot answer.

The comparison is like for like by construction: the unguessable set is computed with the
harness's own prior (`eval_window.prior_best`), so "0 of 177" and this figure count the
same rows. Visibility is not a filter here, because a pointer reaches any offset in the
page; restricting to the 512-byte window would be measuring the model's reach and not the
path's.

Scores come from the checkpoint, which is what makes this a pointer rather than a regex:
the candidate's own bytes are scored where the slot sits, and the literal the template
puts after the slot is scored by feeding the candidate back through the model. Both come
from `copy_ceiling`, so there is one implementation of each and this script adds only the
composition.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import torch

import eval_window as W
import train_intent as T
from copy_ceiling import boundary_scores, own_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "tool_system"))
import pointer as P                        # noqa: E402  (wants the path above)
import spanselect as S                     # noqa: E402

EOT = 256
TOOL_PREFIX = T.TOOL_PREFIX
RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"


def prior_over(rows):
    """Per family, what always answering its commonest target would score.

    The same computation the window harness uses, over the same rows, so the reading
    column here and the 0 of 177 there are the same set rather than two sets that
    resemble each other.
    """
    best = {}
    for family in {r.get("family", "?") for r in rows}:
        wants = [W.normalise(str(r.get("target", "")))
                 for r in rows if r.get("family", "?") == family]
        best[family] = max(Counter(wants).values()) / max(1, len(wants))
    return best


def band(n, total):
    if not total:
        return [0.0, 0.0]
    p = n / float(total)
    half = 1.96 * (p * (1.0 - p) / total) ** 0.5
    return [round(100 * max(0.0, p - half), 1), round(100 * min(1.0, p + half), 1)]


# The literals that tell a grammar its slot holds a number rather than a token. These
# are read off the template and never off the answer: a slot followed by ` days` or
# ` dollars` is a measure, and a slot followed by ` to my shopping list` is a thing.
# Declaring a kind is also the only way to stop the two failures the pointer actually
# had - a span that ran across the template boundary, and a span that began inside a
# word - because neither is a scoring failure and no better score removes it.
MEASURES = (b" dollars", b" cents", b" days", b" weeks", b" months", b" years",
            b" minutes", b" hours", b" times", b" percent")


def declare_for(suffix, room):
    """The slot a grammar would declare for a value followed by `suffix`.

    A measure gets digits and a short width, anything else gets whole tokens and a
    roomy one. Returns None when the tail cannot hold even one byte, so the caller can
    say the value is unanswerable rather than silently choosing a shorter one.
    """
    if room < 1:
        return None
    if suffix and suffix.startswith(MEASURES):
        return S.declare(1, min(6, room), "digits")
    return S.declare(1, min(24, room), "word")


def served():
    """The decoder the product ships, for the rows that carry nothing to copy.

    A routed system answers a `control` or `none` row from the decoder and a
    value-bearing row from the pointer, and the two are different halves of one product
    rather than two competitors. Enabled here because this script exists to read that
    half too; the checkpoint is the one the unit runs.
    """
    os.environ.setdefault("REBAR_DECODER", "1")
    os.environ.setdefault("REBAR_INTENT_CKPT",
                          "/data/ornith-byte/rebar8_intent_v3d.pt")
    import intent_decoder
    return intent_decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--carry", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lo", type=int, default=1,
                    help="the width a slot declares, low end")
    ap.add_argument("--hi", type=int, default=12,
                    help="the width a slot declares, high end")
    ap.add_argument("--declare", action="store_true",
                    help="declare each slot's kind and width from the template's own "
                         "literal instead of one width for the whole page")
    ap.add_argument("--route", action="store_true",
                    help="answer rows that carry no value with the shipped decoder "
                         "rather than refusing them, as a routed product would")
    ap.add_argument("--no-boundary", dest="boundary", action="store_false",
                    help="score candidates by their own bytes only")
    ap.add_argument("--boundary-tail", type=int, default=3, dest="boundary_tail")
    ap.add_argument("--boundary-top", type=int, default=64, dest="boundary_top")
    ap.add_argument("--doc-budget", type=int, default=512, dest="doc_budget",
                    help="bytes of the page shown to the model. The selector "
                         "still searches the whole page: the model's reach is one "
                         "window by measurement, so showing it more cannot change "
                         "a score and costs the memory the cost probe recorded "
                         "(5.28 GB for a 32 KB page at batch 1)")
    ap.add_argument("--tag", default="readpath")
    ap.add_argument("--out", default=None)
    ap.add_argument("--runlog", default=RUNLOG)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    carry = a.carry or a.window
    model, ck, kw, pidx = T.load_model(a.ckpt, dev)
    model.window = a.window
    model.carry = carry
    model.win_kv = carry
    for blk in getattr(model, "blocks", []):
        blk.window = a.window
    model.eval()

    # The prior is computed over every row in the file and not over the ones a limit
    # leaves: a family's commonest target is a property of the corpus, and measuring it
    # on twenty rows would call every family guessable and empty the reading column.
    everything = [json.loads(line) for line in open(a.val, encoding="utf-8")]
    best = prior_over(everything)
    rows = everything[:a.limit] if a.limit else everything
    D = served() if a.route else None

    results, times = [], []
    for index, row in enumerate(rows):
        got, want = None, str(row.get("target", "")).encode()
        family = row.get("family", "?")
        doc = str(row.get("text", "")).encode()
        values = row.get("values") or []
        entry = {"family": family, "doc_bytes": len(doc),
                 "unguessable": (row.get("answer_at") is not None
                                 and best.get(family, 0.0) < 0.05)}
        if not values:
            if D is not None:
                said = D.decode(str(row.get("question", "")))
                entry.update(
                    exact=bool(said) and (W.normalise(said)
                                          == W.normalise(str(row.get("target", "")))),
                    refused=None if said else "the decoder answered nothing",
                    routed="decoder", command=said or None)
            else:
                entry.update(exact=False, refused="no value in the row")
            results.append(entry)
            continue
        value = str(values[0]).encode()
        at = want.find(value)
        if at < 0 or not value:
            entry.update(exact=False, refused="the value is not in the target")
            results.append(entry)
            continue
        prefix, suffix = want[:at], want[at + len(value):]
        room = len(want) - at
        if a.declare:
            slot = declare_for(suffix, room)
            if slot is None:
                entry.update(exact=False,
                             refused="the value is longer than the tail")
                results.append(entry)
                continue
        else:
            hi = min(a.hi, room)
            if hi < a.lo:
                entry.update(exact=False,
                             refused="the value is longer than the tail")
                results.append(entry)
                continue
            slot = S.declare(a.lo, hi)
        entry["expressible"] = slot.hi >= max(slot.lo, len(value))
        entry["kind"] = slot.kind

        # The page the model is shown and the page the selector searches are different
        # things on purpose. The model attends one window, so bytes beyond it cannot
        # change a score - that is measured, not assumed, and it is why a 32 KB page
        # costs 5.28 GB for nothing. The selector still proposes from the whole page,
        # because reaching beyond the model's window is the entire job.
        shown = doc[-a.doc_budget:] if a.doc_budget else doc
        prompt = [EOT] + list(shown) + list(TOOL_PREFIX)
        ids = torch.tensor([prompt + list(want[:-1])], device=dev,
                           dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        head = logits[0, len(prompt) - 1:len(prompt) - 1 + len(want)]
        log_probs = torch.log_softmax(head.float(), dim=-1)

        def own(span, _lp=log_probs, _at=at):
            return float(own_score(_lp, _at, span, True))

        pool, bfun = None, None
        if a.boundary:
            literal = list(suffix[:a.boundary_tail]) or [10]
            if a.boundary_top:
                pool = sorted(S.candidates(doc, slot),
                              key=lambda c: -own(c))[:a.boundary_top]
            else:
                pool = sorted(S.candidates(doc, slot))
            scored = boundary_scores(model, torch, pidx, dev, prompt, want, at,
                                     pool, literal)
            bfun = lambda span, _s=scored: _s.get(span, float("-inf"))  # noqa: E731
        rd = P.read(doc, prefix, suffix, slot, own=own, boundary=bfun,
                    spans=pool)
        got = rd.command
        times.append(time.time() - t0)
        entry.update(exact=(got is not None and got.strip() == want.strip()),
                     refused=rd.refused, value=rd.value.decode("utf-8", "replace")
                     if rd.value else None,
                     evidence=rd.evidence, signals=rd.signals,
                     command=got.decode("utf-8", "replace") if got else None,
                     want=row.get("target"))
        results.append(entry)
        if (index + 1) % 50 == 0:
            print("  %d/%d" % (index + 1, len(rows)), flush=True)

    def bucket(name, group):
        n = len(group)
        hits = sum(1 for r in group if r["exact"])
        print("  %-22s n=%-4d exact %5.1f%%" % (name, n, 100.0 * hits / max(1, n)))
        return n, hits

    print()
    n, hits = bucket("all rows", results)
    with_value = [r for r in results if r.get("kind")]
    value_n, value_hits = bucket("rows with a value", with_value)
    routed = [r for r in results if r.get("routed")]
    if routed:
        bucket("rows routed to the decoder", routed)
    hard = [r for r in results if r["unguessable"]]
    hard_n, hard_hits = bucket("a guess cannot answer", hard)
    refused = sum(1 for r in results if r["refused"])
    print("  refused by the path     %5.1f%%  (%d)"
          % (100.0 * refused / max(1, n), refused))
    print()
    for family in sorted({r["family"] for r in results}):
        bucket(family, [r for r in results if r["family"] == family])

    summary = {
        "ckpt": a.ckpt, "window": a.window, "rows": n,
        "exact_pct": round(100.0 * hits / max(1, n), 1),
        "exact_ci_pct": band(hits, n),
        "unguessable_n": hard_n,
        "unguessable_exact_n": hard_hits,
        "unguessable_exact_pct": round(100.0 * hard_hits / max(1, hard_n), 1),
        "unguessable_ci_pct": band(hard_hits, hard_n),
        "refused_n": refused,
        "declare": bool(a.declare), "route": bool(a.route),
        "pointer_n": value_n, "pointer_exact_n": value_hits,
        "routed_n": len(routed),
        "kinds": sorted({r.get("kind") for r in with_value if r.get("kind")}),
        "lo": a.lo, "hi": a.hi, "boundary": bool(a.boundary),
        "boundary_tail": a.boundary_tail, "boundary_top": a.boundary_top,
        "doc_budget": a.doc_budget,
        "p50_ms": round(1000 * sorted(times)[len(times) // 2], 1) if times else None,
        "tag": a.tag,
    }
    print()
    print("pointer: exact %.1f%% (%d/%d, CI %s), reading column %.1f%% (%d/%d, CI %s)"
          % (summary["exact_pct"], hits, n, summary["exact_ci_pct"],
             summary["unguessable_exact_pct"], hard_hits, hard_n,
             summary["unguessable_ci_pct"]))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as handle:
            json.dump(dict(summary, results=results), handle, indent=1)
        print("wrote %s" % a.out)
    if a.runlog:
        with open(a.runlog, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(summary, path="pointer", kind="eval",
                                         at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
                         + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
