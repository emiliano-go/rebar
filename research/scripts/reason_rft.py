"""R1 stage-3 / STaR / RFT analog for the reasoning arm, revised per the papers.

Loop (Zelikman et al. STaR, NeurIPS'22; Yuan et al. RFT, EMNLP'23):
  mine      Argmax whole-text decode of composed/negation TRAIN prompts;
            prompts whose tail != gold tail are the failure set.
  sample    Per failure prompt: sample k traces at temp 0.8, keep only
            traces whose canonical tail verifies (doorman replay outcome
            == gold outcome; exact tail required when the gold trace
            contains a query, whose execution leaves no records).
            Selection among verified: group by normalized tail, prefer
            the majority tail, shortest trace within the group (RFT
            dedup-by-structure + self-consistency preference). Cap 2
            distinct tails per prompt.
            Rationalization (STaR §3.2): prompts with zero verified
            samples get a second pass hinted with the first half of the
            gold trace as a generation prefix; the trained pair is still
            (text -> full sampled trace) with no hint visible, exactly
            STaR's semantics. Higher temperature alone is NOT used as a
            substitute (STaR §5: it buys right answers via wrong traces).
  build     Training set = SFT-2 programmatic mix (reason_intent2) with
            verified self-traces x2 folded in. Per STaR, retrain FROM
            THE BASE ARM (v3d), not continually from the sampler, to
            avoid overfitting the sampler's own distribution.

Serving/training afterwards (separate step, existing trainer):
  training/train_intent.py --ckpt ../rebar/models/rebar-intent-v3d.pt \
    --out /tmp/reason_arm3.pt --data /tmp/reason_rft_data \
    --steps 2000 --batch 8 --seq 512 --lr 1e-4 --val-every 500 \
    --save-every 250

Env: REASON_CKPT (sampler arm, default /tmp/reason_arm2.pt)
     MINE_COMP=600 MINE_NEG=200 SAMPLE_K=8 SAMPLE_K_RAT=4 SAMPLE_TEMP=0.8
     SAMPLE_N=<cap failure prompts in sample stage, smoke runs only>

Stages run explicitly; nothing runs on import.
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "research", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
os.environ.setdefault("REBAR_DECODER_BACKEND", "torch")
CKPT = os.environ.get("REASON_CKPT", "/tmp/reason_arm2.pt")
os.environ.setdefault("REBAR_INTENT_CKPT", CKPT)
os.environ.setdefault("REBAR_CONSTRAIN", "0")
import torch  # noqa: E402,F401  before decoder/model paths can shadow stdlib
from reason_sample import outcome, seeded_ctl  # noqa: E402

FAILURES = "/tmp/reason_failures.jsonl"
VERIFY_ROOT = "/tmp/rebar_rft_verify"
TOOL_PREFIX = b"\ntool> "


def norm_tail(t):
    return " ".join(t.strip().lower().split())


def verify(gold_target, raw):
    """True when a sampled trace's tail verifies against the gold tail."""
    if " >> " not in raw or "�" in raw:
        return False
    trace, tail = raw.rsplit(" >> ", 1)
    gold_trace, gold_tail = gold_target.rsplit(" >> ", 1)
    if "step 1" in gold_trace and "step 1" not in trace:
        return False
    if "action query" in gold_trace:
        return norm_tail(tail) == norm_tail(gold_tail)
    gold_sig = outcome(seeded_ctl(VERIFY_ROOT), gold_tail.strip())
    sample_sig = outcome(seeded_ctl(VERIFY_ROOT), tail.strip())
    return gold_sig is not None and sample_sig == gold_sig


def sample_traces(model, stepper_cls, text, k, temp, hint="",
                  max_new=320):
    """Sample k raw outputs (trace + tail) for one prompt.

    hint, when given, is gold trace text the sampler continues from
    (STaR rationalization); the returned strings include the hint, so
    training pairs are plain (text -> trace+tail) with no hint marker.
    """
    from constants import EOT
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX) \
        + list(bytes(hint, "utf-8"))
    outs = []
    for _ in range(k):
        st = stepper_cls(model, window=int(getattr(model, "window", 128)))
        with torch.no_grad():
            logits = st.chunk(torch.tensor([prompt], dtype=torch.long))
            nxt_logits = logits[0, -1].float()
            body = []
            for _step in range(max_new):
                probs = torch.softmax(nxt_logits / temp, dim=-1)
                probs[256:] = 0
                probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1))
                if nxt in (EOT, 10):
                    break
                body.append(nxt)
                lg = st.byte(torch.tensor([[nxt]], dtype=torch.long))
                nxt_logits = lg[0, -1].float()
        outs.append(hint + bytes(body).decode("utf-8", "replace"))
    return outs


def select(hits):
    """Majority-tail preference, shortest trace in group, cap 2 tails."""
    groups = {}
    for raw in hits:
        groups.setdefault(norm_tail(raw.rsplit(" >> ", 1)[1]), []).append(raw)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), len(g[0])))
    picked = []
    for g in ordered:
        picked.append(min(g, key=len))
        if len(picked) >= 2:
            break
    return picked


def stage_mine():
    import intent_decoder as D  # env ckpt/constrain set at module top
    rows = [json.loads(line)
            for line in open("/tmp/reason_intent/train.jsonl")]
    comp = [r for r in rows if "step 1" in r["target"]
            and "exclude" not in r["target"]]
    neg = [r for r in rows if "exclude" in r["target"]]
    rng = random.Random(3)
    rng.shuffle(comp)
    rng.shuffle(neg)
    comp = comp[:int(os.environ.get("MINE_COMP", "600"))]
    neg = neg[:int(os.environ.get("MINE_NEG", "200"))]
    subset = [("compound", r) for r in comp] + [("negation", r) for r in neg]
    got = D.decode_many([r["text"] for _, r in subset], batch=16,
                        max_new=300, constrain=False)
    fails, ok = [], {"compound": 0, "negation": 0}
    for (kind, r), g in zip(subset, got):
        gold = r["target"].rsplit(" >> ", 1)[1].strip()
        if g.strip() == gold:
            ok[kind] += 1
        else:
            fails.append({"text": r["text"], "target": r["target"],
                          "kind": kind, "got": g.strip()})
    with open(FAILURES, "w") as fh:
        for r in fails:
            fh.write(json.dumps(r) + "\n")
    print("mine: compound ok %d/%d negation ok %d/%d failures %d -> %s"
          % (ok["compound"], len(comp), ok["negation"], len(neg),
             len(fails), FAILURES), flush=True)
    return fails


def stage_sample(failures, out_path):
    sys.path.insert(0, os.path.join(ROOT, "model"))
    sys.path.insert(0, os.path.join(ROOT, "organ"))
    from loader import load_arm
    from kvcache import SlowStepper
    model, _ck = load_arm(CKPT)
    k = int(os.environ.get("SAMPLE_K", "8"))
    k_rat = int(os.environ.get("SAMPLE_K_RAT", "4"))
    temp = float(os.environ.get("SAMPLE_TEMP", "0.8"))
    cap = int(os.environ.get("SAMPLE_N", "0")) or len(failures)
    kept_rows, no_yield = [], []
    t0 = time.time()
    with open(out_path, "w") as fh:
        for idx, row in enumerate(failures[:cap]):
            hits = [r for r in sample_traces(model, SlowStepper,
                                             row["text"], k, temp)
                    if verify(row["target"], r)]
            if not hits:
                # STaR rationalization: hint with the gold trace's first
                # step, sample continuations, verify the same way
                gold_trace = row["target"].rsplit(" >> ", 1)[0]
                hint = gold_trace.split(" ; ")[0] + " ; "
                if len(hint) < len(gold_trace):
                    hits = [r for r in sample_traces(
                        model, SlowStepper, row["text"], k_rat, 0.7,
                        hint=hint) if verify(row["target"], r)]
            picked = select(hits)
            if picked:
                for h in picked:
                    fh.write(json.dumps(
                        {"text": row["text"], "target": h}) + "\n")
                fh.flush()
                kept_rows.append(row)
            else:
                no_yield.append(row)
            if (idx + 1) % 25 == 0:
                print("  sample %d/%d yielded %d (%.0fs)"
                      % (idx + 1, min(cap, len(failures)), len(kept_rows),
                         time.time() - t0), flush=True)
    with open("/tmp/reason_rft_noyield.jsonl", "w") as fh:
        for r in no_yield:
            fh.write(json.dumps(r) + "\n")
    print("sample: yielded %d/%d prompts -> %s (%.0fs)"
          % (len(kept_rows), min(cap, len(failures)), out_path,
             time.time() - t0), flush=True)
    return kept_rows, no_yield


def stage_build(rft_path="/tmp/reason_rft.jsonl"):
    """RFT train dir: SFT-2 programmatic mix + verified self-traces x2.

    Retrain from the base arm on this (STaR: fresh from pretrain each
    round, not continual), per the command in the module docstring.
    """
    outdir = "/tmp/reason_rft_data"
    os.makedirs(outdir, exist_ok=True)
    base = [json.loads(line)
            for line in open("/tmp/reason_intent2/train.jsonl")]
    rft = [json.loads(line) for line in open(rft_path)] \
        if os.path.exists(rft_path) else []
    triples = []
    if os.path.exists("/tmp/reason_triples.jsonl"):
        triples = [json.loads(line)
                   for line in open("/tmp/reason_triples.jsonl")]
        base = base + triples
    rng = random.Random(11)
    mix = base + rft * 2
    rng.shuffle(mix)
    with open(os.path.join(outdir, "train.jsonl"), "w") as fh:
        for r in mix:
            fh.write(json.dumps({"text": r["text"],
                                 "target": r["target"]}) + "\n")
    import shutil
    shutil.copy("/tmp/reason_intent/val.jsonl",
                os.path.join(outdir, "val.jsonl"))
    print("build: base %d + verified %d x2 = %d -> %s"
          % (len(base), len(rft), len(mix), outdir), flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/reason_rft.jsonl"
    if stage in ("mine", "all"):
        stage_mine()
    if stage in ("sample", "all"):
        failures = [json.loads(line) for line in open(FAILURES)]
        stage_sample(failures, out_path)
    if stage in ("build", "all"):
        stage_build(out_path)


if __name__ == "__main__":
    main()
