"""Gates for the long-document training path in train_intent.py.

The three things S2 needs are all silent when they are wrong. A slice that
misses the answer teaches a model to answer from nothing. A mask that scores the
document spends most of the gradient on leases and notices, and the loss curve
looks *better* for it. A recipe that changes the short path makes every earlier
rung incomparable while still printing a plausible number.

So each is checked as a property rather than described in a comment:

  1. The budget is exact: the sequence lands on `seq` bytes, no overflow.
  2. The mask is the target and its terminator, and nothing else.
  3. The document slice contains the answer-bearing line, wherever it sits.
  4. The depth is sampled rather than fixed, or the model sees one shape.
  5. A document that fits is presented whole.
  6. Rows that cannot fit are dropped, not truncated into a broken command.
  7. The ids read back as document, question, prefix and target in that order.
  8. A mask of ones reproduces the unmasked loss, which is the proof that the
     short-pair recipe is unchanged.
  9. The reach is one number written to all four names, by one function the
     trainer and the scorer share, so the two cannot disagree about geometry.
 10. A run enters the log before its first step and again when it ends, with one
     shape for both, so a tool can see a live run and cannot mistake it for a
     finished one.
 11. The carry's graph is set by that same function and left alone when nobody asks,
     because a default that cut it would change what every existing run means.
"""
import json
import os
import random
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_intent as T  # noqa: E402

# v4 is v3 with one field added: the bytes each document had to be read for,
# checked byte-identical on text, question and target across all 9,760 rows, so a
# stage trained on it differs from the v3 stages in the loss and nothing else.
CORPUS = "/data/ornith-byte/longctx/v4/train.jsonl"
SEQ = 1024
FAILS = []
CHECKED = []


def gate(name, ok, detail=None):
    CHECKED.append(name)
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def rows():
    if not os.path.exists(CORPUS):
        return []
    out = []
    with open(CORPUS, encoding="utf-8") as handle:
        for line in handle:
            out.append(json.loads(line))
            if len(out) >= 400:
                break
    return out


def offsets(doc, part):
    """Every place the slice occurs in the document."""
    text = part.decode("utf-8", "replace") if isinstance(part, bytes) else part
    hits, start = [], doc.find(text)
    while start >= 0 and len(hits) < 64:
        hits.append(start)
        start = doc.find(text, start + 1)
    return hits


def main():
    print("long-document training: what the mask scores and what the slice shows")
    data = rows()
    if not data:
        print("LONG-SKIP: no corpus at %s" % CORPUS)
        return 0
    long_rows = [r for r in data if r.get("answer_at") is not None
                 and len(r.get("text", "")) > 1200]
    gate("the corpus offers rows longer than the sequence", bool(long_rows),
         len(long_rows))
    if not long_rows:
        print("LONG-SKIP: no usable rows")
        return 0
    row = long_rows[0]
    q, t = row["question"], row["target"]

    # 1. the budget is exact, so nothing overflows
    budget = T.long_budget(SEQ, q, t)
    used = 1 + budget + 1 + len(q) + len(T.TOOL_PREFIX) + len(t) + 2
    gate("the layout uses exactly the sequence, byte for byte", used == SEQ,
         (used, SEQ))
    ids, mask = T.long_example(row, SEQ, random.Random(0))
    gate("a built example is the sequence length", len(ids) == SEQ, len(ids))
    gate("its mask is one shorter than the ids", len(mask) == SEQ - 1, len(mask))

    # 2. only the target and its terminator are scored
    gate("the mask scores the target and its terminator and nothing else",
         sum(mask) == len(t) + 2, (sum(mask), len(t) + 2))
    first_one = mask.index(1)
    gate("nothing before the target is scored",
         first_one == len(mask) - sum(mask), (first_one, len(mask) - sum(mask)))
    gate("the scored run is contiguous",
         mask[first_one:] == [1] * (len(mask) - first_one))

    # 2b. the value-only objective asks for the bytes that were read and not the
    #     sentence around them. The template is most of the target and the stage
    #     already knows it, so a loss over all of it is mostly a loss on what the
    #     stage can already write - the dilution item 10 measured at short range.
    read_rows = [r for r in long_rows if r.get("values")]
    gate("the corpus records what each document had to be read for",
         bool(read_rows), (len(read_rows), len(long_rows)))
    if read_rows:
        vr = read_rows[0]
        vq, vt = vr["question"], vr["target"]
        vb = T.long_budget(SEQ, vq, vt)
        plen = vb + 1 + len(vq) + len(T.TOOL_PREFIX)
        _, whole = T.long_example(vr, SEQ, random.Random(0))
        _, asked = T.long_example(vr, SEQ, random.Random(0), value_only=True)
        vbody = vt.encode("utf-8")
        want = set()
        for value in vr["values"]:
            needle = str(value).encode("utf-8")
            at = vbody.find(needle)
            while at >= 0:
                want.update(range(at, at + len(needle)))
                at = vbody.find(needle, at + 1)
        got = {i for i, one in enumerate(asked[plen:plen + len(vt)]) if one}
        gate("the value-only mask scores exactly the bytes that were read",
             got == want, (sorted(got)[:6], sorted(want)[:6]))
        gate("and fewer bytes than the whole target",
             len(got) < len(vt), (len(got), len(vt)))
        gate("and never a byte the whole-target mask would drop",
             all(a <= b for a, b in zip(asked, whole)))
        gate("and keeps the terminator scored so a command still stops",
             asked[-2:] == [1, 1], asked[-2:])
        # a control or a negative has nothing to read: asking it for a value
        # would leave it no gradient at all, so it keeps the whole target
        plain = dict(vr)
        plain["values"] = []
        _, fallback = T.long_example(plain, SEQ, random.Random(0),
                                     value_only=True)
        _, normal = T.long_example(plain, SEQ, random.Random(0))
        gate("a row with nothing to read keeps the whole target when asked "
             "for values", fallback == normal, (sum(fallback), sum(normal)))

    # 3. the answer-bearing line is inside the slice
    doc, at = row["text"], int(row["answer_at"])
    part = T.long_slice(doc, budget, at, random.Random(0))
    hits = offsets(doc, part)
    gate("the slice is no longer than the budget",
         len(part.encode("utf-8")) <= budget, (len(part.encode("utf-8")), budget))
    gate("the answer offset falls inside the slice",
         any(h <= at < h + len(part) for h in hits), hits[:3])

    # 3b. the reach binds before the sequence does. The first S2 run used the
    #     sequence as the budget, which showed about half its draws an answer
    #     further back than the window could attend - so it trained a model to
    #     answer from nothing and read the result as being about reach.
    win = 512
    reach = T.long_budget(SEQ, q, t, win)
    gate("a reach shortens the budget below the sequence's room", reach < budget,
         (reach, budget))
    gate("the slice and the question fit inside the reach",
         reach + 1 + len(q) + len(T.TOOL_PREFIX) <= win, reach)
    part_w = T.long_slice(doc, reach, at, random.Random(0))
    gate("with a reach the slice still carries the answer",
         any(h <= at < h + len(part_w) for h in offsets(doc, part_w)))
    gate("and the answer is never further back than the reach",
         len(part_w) + 1 + len(q) + len(T.TOOL_PREFIX) <= win, len(part_w))

    # 4. depth is sampled, not fixed
    seen = {T.long_slice(doc, budget, at, random.Random(seed))[:40]
            for seed in range(12)}
    gate("the answer lands at different depths across draws", len(seen) > 3,
         len(seen))

    # 5. a document that fits is presented whole
    short = dict(row)
    short["text"] = row["text"][:300].replace("\n", " ")
    short["answer_at"] = 100
    one, m = T.long_example(short, SEQ, random.Random(1))
    piece = T.long_slice(short["text"], budget, 100, random.Random(1))
    gate("a short document is presented whole",
         piece == short["text"], (len(piece), len(short["text"])))
    gate("and its mask still scores only the target", sum(m) == len(t) + 2,
         sum(m))

    # 6. rows that cannot fit are dropped rather than truncated
    huge = dict(row)
    huge["question"] = "q" * SEQ
    gate("a row whose question fills the sequence is dropped",
         T.long_example(huge, SEQ, random.Random(0)) is None)

    # 7. the ids read back as document, question, prefix, target
    want = (piece.encode("utf-8") + b"\n" + q.encode("utf-8")
            + T.TOOL_PREFIX + t.encode("utf-8"))
    got = bytes(one[1:1 + len(want)])
    gate("the ids carry document, question, prefix and target in order",
         got == want, got[-40:])

    # 8. a mask of ones reproduces the unmasked loss, so the short recipe is
    #    arithmetically unchanged by the presence of a mask at all
    try:
        import torch
        import torch.nn.functional as F
        torch.manual_seed(0)
        ids = torch.randint(0, 260, (2, 17))
        logits = torch.randn(2, 17, 260)
        plain = F.cross_entropy(logits[:, :-1].reshape(-1, 260),
                                ids[:, 1:].reshape(-1))
        ones = torch.ones(2, 16)
        gate("an all-ones mask is the unmasked loss",
             abs(float(plain) - float(T.masked_loss(logits, ids, ones))) < 1e-6,
             float(T.masked_loss(logits, ids, ones)))
        zeros = torch.zeros(2, 16)
        gate("an all-zero mask cannot divide by zero",
             float(T.masked_loss(logits, ids, zeros)) == 0.0)
        # A long example is scored on a few dozen bytes and a packed short stream
        # on a thousand, so averaging over scored positions would hand the
        # document about three per cent of the gradient. That would make "the
        # model cannot read" a property of the arithmetic rather than of the
        # model, so both the value and the fact that it is not the weighted mean
        # are gated.
        sparse = torch.zeros(2, 16)
        sparse[0, :3] = 1
        sparse[1, :] = 1
        flat = F.cross_entropy(logits[:, :-1].reshape(-1, 260),
                               ids[:, 1:].reshape(-1),
                               reduction="none").view(2, -1)
        per = [(flat[i] * sparse[i]).sum() / sparse[i].sum() for i in range(2)]
        want = (per[0] + per[1]) / 2
        got = float(T.masked_loss(logits, ids, sparse))
        gate("each sample counts once, however few of its bytes are scored",
             abs(got - float(want)) < 1e-6, (got, float(want)))
        weighted = float((flat * sparse).sum() / sparse.sum())
        gate("and that is not the position-weighted mean",
             abs(got - weighted) > 1e-3, (got, weighted))
    except ImportError:
        print("  %-62s %s" % ("torch absent, loss identity unchecked", "skip"))

    # The geometry lives in one place, called by the trainer and by the scorer, because
    # two copies of it are how they drift apart (plan section 2.28). No torch needed
    # here: a model is anything that carries the four names and a list of blocks.
    class _Arm(object):
        window = 128
        carry = 128
        win_kv = 128
        tile = 512

        class _Block(object):
            window = 128

        def __init__(self):
            self.blocks = [self._Block(), self._Block()]

    arm = _Arm()
    T.set_geometry(arm, 512, 384, 64)
    gate("the reach is set in all four names at once",
         (arm.window, arm.carry, arm.win_kv) == (512, 384, 384),
         (arm.window, arm.carry, arm.win_kv))
    gate("and in every block, which is the one the mask reads",
         all(block.window == 512 for block in arm.blocks),
         [block.window for block in arm.blocks])
    gate("the tile travels with the reach instead of being left behind",
         arm.tile == 64, arm.tile)
    fresh = _Arm()
    used = T.set_geometry(fresh, 512)
    gate("a missing carry follows the window rather than the old value",
         (used, fresh.carry, fresh.win_kv) == (512, 512, 512),
         (used, fresh.carry, fresh.win_kv))

    # The carry's graph is the fifth geometry name, and it is the only one whose
    # default has to be "unchanged": every run before this parameter existed carries no
    # `detach_carry` at all, so a default that set one would silently change what those
    # runs mean - the same drift the four names above already cost a round.
    gate("a caller that does not ask leaves the carry graph alone",
         not hasattr(fresh, "detach_carry"),
         getattr(fresh, "detach_carry", "<absent>"))
    T.set_geometry(arm, 512, 384, 64, True)
    gate("the carry graph travels with the reach when it is asked for",
         getattr(arm, "detach_carry", None) is True,
         getattr(arm, "detach_carry", "<absent>"))

    # The row set travels with the number. Two reports can agree on a percentage and
    # disagree about the rows behind it, which is how a round was lost to comparing a
    # mostly-canonical corpus with a rewritten one (plan section 2.18). A digest makes
    # that checkable by a later reader instead of remembered by the person who ran it.
    same = [{"text": "a", "target": "b"}, {"text": "c", "target": "d"}]
    gate("the same rows always give the same digest",
         T.rows_digest(same) == T.rows_digest(list(same)), T.rows_digest(same))
    gate("and it is short enough to sit on a report line",
         len(T.rows_digest(same)) == 16, T.rows_digest(same))
    gate("one changed row changes the digest",
         T.rows_digest(same) != T.rows_digest([same[0], {"text": "c", "target": "D"}]))
    gate("key order in the source file cannot change the digest",
         T.rows_digest([{"text": "a", "target": "b"}])
         == T.rows_digest([{"target": "b", "text": "a"}]))
    gate("the digest identifies rows, not a row count",
         T.rows_digest(same) != T.rows_digest([same[0]]))
    # The compressor has to be a registered module on the model, built from the
    # per-head width, before the optimizer is constructed. A lazily created one sits
    # outside model.parameters(), is trained by nothing, and the run reports the
    # mechanism failing when it was never wired - which is the silent version of this
    # whole item.
    class _Stub(T.torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.d = 8
            self.blank = T.torch.nn.Parameter(T.torch.zeros(1))
            self.blocks = [T.torch.nn.Module()]
            self.blocks[0].h = 2

    stub = _Stub()
    T.set_geometry(stub, 128, summary=4, rate=4, recon=0.5)
    gate("the compressor is built for the per-head width, not the model width",
         stub.summary_conv is not None
         and stub.summary_conv.conv.in_channels == 4,
         stub.summary_conv.conv.in_channels if stub.summary_conv else None)
    gate("and it is a registered parameter, so the optimizer can see it",
         any(p is stub.summary_conv.conv.weight for p in stub.parameters()))
    gate("and it lives on the model's device, not the one it was built on",
         stub.summary_conv.conv.weight.device == stub.blank.device,
         stub.summary_conv.conv.weight.device)
    gate("the reconstruction weight travels with the recipe",
         abs(stub.recon_weight - 0.5) < 1e-9)

    # The hardwired induction bias: candidates must be exactly the byte after
    # the last previous occurrence of the n-gram, checked against a brute-force
    # scan, and the strength must be a registered parameter set_geometry built.
    from model.v6 import copy_candidates
    _rng = T.random.Random(3)
    _ids = T.torch.tensor([[256] + [_rng.randrange(97, 123) for _ in range(40)]
                           + [_rng.randrange(97, 123) for _ in range(10)]])
    _ids[0, 20:24] = _ids[0, 1:5]
    _cand = copy_candidates(_ids, 2)[0].tolist()
    _brute = []
    for i in range(_ids.shape[1]):
        got = -1
        if i >= 1:
            for j in range(i - 1, 0, -1):
                if _ids[0, j - 1].item() == _ids[0, i - 1].item() \
                        and _ids[0, j].item() == _ids[0, i].item():
                    got = _ids[0, j + 1].item() if j + 1 < _ids.shape[1] else -1
                    break
        _brute.append(got)
    gate("copy candidates are the byte after the last previous n-gram",
         _cand == _brute, (_cand[:8], _brute[:8]))
    T.set_geometry(stub, 128, summary=6, rate=4, copy=4)
    gate("the copy strength is a registered parameter before the optimizer",
         stub.copy_ngram == 4
         and any(p is stub.copy_beta for p in stub.parameters()),
         stub.copy_ngram)
    try:
        T.set_geometry(stub, 128, copy=9)
        copy_said = ""
    except ValueError as why:
        copy_said = str(why)
    gate("an n-gram wider than the folding holds is refused, not aliased",
         "1..8" in copy_said, copy_said[:80])
    T.set_geometry(stub, 128, summary=6, rate=4, pointer=1)
    gate("the learned pointer's matchers are registered before the optimizer",
         stub.pointer_head == 1
         and any(p is stub.ptr_q.weight for p in stub.parameters())
         and any(p is stub.ptr_k.weight for p in stub.parameters())
         and any(p is stub.ptr_gate.weight for p in stub.parameters()),
         stub.pointer_head)

    # Randomised ratio (Activation Beacon): one conv per rate, built before the
    # optimizer like the single-rate one, with the construction rate also
    # registered under the old `conv` name so a single-rate checkpoint's
    # compressor migrates instead of dropping.
    T.set_geometry(stub, 128, summary=6, rate=4, recon=0.5, rates=[2, 4, 8])
    multi = stub.summary_conv
    gate("a multi-rate compressor builds one conv per rate",
         sorted(multi.convs) == ["2", "4", "8"]
         and multi.convs["2"].kernel_size == (2,)
         and multi.convs["8"].stride == (8,),
         sorted(multi.convs))
    gate("and the construction rate is the same module under the old name",
         multi.conv is multi.convs["4"])
    gate("and every rate's conv is a registered parameter",
         all(any(p is c.weight for p in stub.parameters())
             for c in multi.convs.values()))
    shaped = T.torch.zeros(1, 1, 16, 4)
    multi.rate = 2
    gate("the deployed rate selects the grouping, not the construction rate",
         multi(shaped).shape == (1, 1, 8, 4), multi(shaped).shape)
    multi.rate = 8
    gate("at the coarsest rate the same input yields an eighth as many slots",
         multi(shaped).shape == (1, 1, 2, 4), multi(shaped).shape)
    kept, migrated = T.migrate_conv_keys(
        ["summary_conv.convs.4.weight", "summary_conv.convs.2.weight",
         "summary_conv.convs.8.bias"],
        {"summary_conv.conv.weight", "summary_conv.conv.bias"}, rate=4)
    gate("a single-rate checkpoint's compressor migrates onto its own rate",
         migrated == ["summary_conv.convs.4.weight"]
         and "summary_conv.convs.2.weight" in kept
         and "summary_conv.convs.8.bias" in kept,
         (kept, migrated))
    try:
        T.set_geometry(stub, 128, summary=0, rates=[2, 4])
        rates_said = ""
    except ValueError as why:
        rates_said = str(why)
    gate("rates with no summaries to deploy are refused, not ignored",
         "summary-rates" in rates_said, rates_said[:80])
    T.set_geometry(stub, 128, summary=0, rate=4, recon=0.0)
    gate("summary 0 leaves no compressor and no term to train",
         stub.summary_conv is None and stub.recon_weight == 0.0)

    # A weight with nothing to reconstruct must refuse rather than run silently.
    try:
        T.set_geometry(stub, 128, summary=0, rate=4, recon=0.5)
        refused = ""
    except ValueError as why:
        refused = str(why)
    gate("a reconstruction weight with no summaries is refused, not ignored",
         "no-op" in refused or "never computed" in refused, refused[:70])

    # Tight-early capacity: the slot budget a step carries. Proteus holds the
    # bottleneck shut while the compressor learns what is worth writing, then opens
    # it, and charges nothing for the schedule.
    marched = [(n, T.summary_schedule(n, 8, 12)) for n in (1, 2, 6, 11, 12, 13, 400)]
    gate("the budget starts at one slot and reaches the cap on the ramp step",
         marched[0][1] == 1 and marched[4][1] == 8 and marched[6][1] == 8, marched)
    gate("and never goes backwards on the way there",
         all(b[1] >= a[1] for a, b in zip(marched, marched[1:])), marched)
    gate("no ramp is the cap unchanged, so earlier rungs keep their arithmetic",
         T.summary_schedule(1, 8) == 8 and T.summary_schedule(999, 8, 0) == 8)
    gate("and a cap of zero stays zero rather than an empty slot",
         T.summary_schedule(5, 0, 10) == 0)

    try:
        T.set_geometry(stub, 128, summary=0, ramp=10)
        ramp_said = ""
    except ValueError as why:
        ramp_said = str(why)
    gate("a ramp with no slots to open is refused, not ignored",
         "ramp" in ramp_said.lower() and "carries none" in ramp_said, ramp_said[:80])
    T.set_geometry(stub, 128, summary=6, rate=4, ramp=10)
    gate("a ramp that has slots to open keeps the cap it will grow into",
         stub.summary_tiles_cap == 6 and stub.summary_ramp == 10,
         (stub.summary_tiles_cap, stub.summary_ramp))

    # The reach is the bank, and compression is part of the bank. Without that the
    # guard refuses every geometry in which a summary is load-bearing, which is
    # every geometry item 26d exists for.
    gate("a carry below the window is legal when the summaries cover it",
         T.check_reach(16384, 4096, 1536, 8) is None)
    gate("and it is still refused when they do not",
         "below --window 16384" in (T.check_reach(16384, 4096, 8, 8) or ""))
    gate("the refusal names the span it computed, not just the two numbers",
         "covers 4160 positions" in (T.check_reach(16384, 4096, 8, 8) or ""))
    gate("no summaries leaves the old rule exactly as it was",
         T.check_reach(8192, 8192) is None
         and T.check_reach(8192, 8191) is not None)

    # A run measured in hours that writes one checkpoint is a single point of failure, and
    # its judgement is a point rather than a curve. The flag's help already said so and the
    # 16,384 stage was launched without it anyway, so the launch says it now.
    gate("a long run with no cadence is told what it loses",
         "one checkpoint at the end" in T.cadence_warning(3000, 0),
         T.cadence_warning(3000, 0))
    gate("a run that saves along the way is not nagged",
         T.cadence_warning(3000, 500) == "")
    gate("and a short smoke is not nagged, because it has nothing to resume",
         T.cadence_warning(30, 0) == "")

    # The direction nobody printed. A missing parameter starts cold, and a run whose
    # compressor began at initialisation cannot be read off its reconstruction column
    # unless that is stated.
    gate("a checkpoint that did not supply a built module says so, and in which direction",
         any("starting cold" in line and "2" in line
             for line in T.load_report(["summary_conv.conv.weight",
                                        "summary_conv.conv.bias"], [])),
         T.load_report(["a", "b"], []))
    gate("nothing is said when the checkpoint supplied everything",
         T.load_report([], []) == [])
    gate("unexpected keys are named rather than announced as ok",
         any("dropped" in line for line in T.load_report([], ["bank.weird"]))
         and not any("ok" in line for line in T.load_report([], ["bank.weird"])),
         T.load_report([], ["bank.weird"]))

    gate("no rows still has a digest rather than an accident",
         T.rows_digest([]) == T.rows_digest([]), T.rows_digest([]))

    # The record is what an audit tool can see, and the S-stage run had no row at all
    # until its last step, so the curve could not be drawn for the run it exists to
    # watch. These gates hold the repair where it can be checked without training: one
    # shape for both events, the end row alone carrying what only the end can know.
    cfg = types.SimpleNamespace(
        tag="recfx", out="/tmp/rec.pt",
        ckpt="/data/ornith-byte/xctx/s4-win/w512-share50-s2400.pt", data="v4",
        steps=600, batch=2, seq=8448, lr=3e-5, seed=7, window=8192, chunk=1024,
        long="/data/ornith-byte/longctx/v4-trainvocab", long_share=0.2,
        value_only=False, deterministic=True, val_every=1200, no_val=False,
        save_every=600, runlog="")
    model = types.SimpleNamespace(tile=512)
    start = T.run_record(cfg, model, 8192, "cuda", [1, 2, 3], "start",
                         base=(1.234, 0.5))
    end = T.run_record(cfg, model, 8192, "cuda", [1, 2, 3], "end",
                       base=(1.234, 0.5),
                       measured={"peak_gb": 7.5, "seconds": 12.0,
                                 "last_loss": 0.4, "val_ce": 0.9,
                                 "val_exact": 0.1, "weights_sha256": "abc"})
    gate("a start row and an end row carry the same keys",
         sorted(start) == sorted(end), sorted(set(start) ^ set(end)))
    gate("the start row leaves what only the end can know empty",
         start["weights_sha256"] is None and start["peak_gb"] is None
         and start["seconds"] is None and end["weights_sha256"] == "abc"
         and end["peak_gb"] == 7.5)
    gate("both rows name the same recipe, so a live row is auditable",
         all(start[k] == end[k] for k in ("tag", "out", "base", "steps", "window",
                                          "carry", "tile", "chunk", "lr", "seed",
                                          "loss", "device")))
    gate("the kind says which row a reader is looking at",
         start["kind"] == "start" and end["kind"] == "end")
    gate("the save cadence is part of the recipe, not an invisible flag",
         start.get("save_every") == 600 and end.get("save_every") == 600,
         (start.get("save_every"), end.get("save_every")))
    gate("and which parameters started cold rather than from the checkpoint",
         start.get("cold_params") == [] and end.get("cold_params") == [],
         (start.get("cold_params"), end.get("cold_params")))
    tmp = "/tmp/rec_gate.jsonl"
    if os.path.exists(tmp):
        os.unlink(tmp)
    cfg.runlog = tmp
    T.record_run(cfg, start)
    cfg.runlog = ""
    T.record_run(cfg, end)
    with open(tmp, encoding="utf-8") as fh:
        lines = [line for line in fh.read().splitlines() if line.strip()]
    gate("a record writes one JSON line, and a log that is off writes none",
         len(lines) == 1 and json.loads(lines[0])["kind"] == "start", lines)
    os.unlink(tmp)

    # The help text is the only artifact that documents the flags, and it was
    # unproducible for as long as one help string carried a bare percent:
    # argparse treats help as a format string, so a reach figure written
    # "0.3% more" raised ValueError and --help exited 1 with a traceback
    # instead of a usage line. No run calls --help, which is exactly why this
    # needs a gate rather than a habit - five flags were added while it was
    # broken and none of them could be seen.
    helped = subprocess.run(
        [sys.executable, os.path.join(HERE, "train_intent.py"), "--help"],
        capture_output=True, text=True, env=dict(os.environ))
    gate("the trainer's help renders, so every flag is documented",
         helped.returncode == 0 and "--summary-tiles" in helped.stdout,
         (helped.returncode, helped.stderr[-160:]))

    # The chunk has a floor the sweep found by falling through it: a chunk that does not
    # end on a tile boundary is a state the model refuses, and it refuses it at the first
    # step of a run that has already loaded its data (plan section 2.46).
    gate("a chunk that is a multiple of the tile is returned unchanged",
         T.aligned_chunk(1024, 512) == 1024 and T.aligned_chunk(512, 512) == 512)
    def refused(chunk, tile):
        try:
            T.aligned_chunk(chunk, tile)
            return ""
        except SystemExit as why:
            return str(why)

    low = refused(256, 512)
    gate("a chunk below the tile is refused, naming both numbers",
         "256" in low and "512" in low and "multiple of the tile" in low, low)
    gate("a chunk that misses a tile boundary is refused above the tile too",
         bool(refused(1000, 512)))
    gate("one call for the whole window has no join to align",
         T.aligned_chunk(0, 512) == 0)

    if FAILS:
        print("LONG-FAILED: %d of %d gate(s)" % (len(FAILS), len(CHECKED)))
        return 1
    print("LONG-OK: %d gate(s), 0 failed" % len(CHECKED))
    return 0


if __name__ == "__main__":
    sys.exit(main())
