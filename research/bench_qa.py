"""Ask a question at the end of a 1 MiB document and score the answer bytes.

Every recall number so far planted a cue and read back a byte. That measures the
index. It does not measure the thing the design is for: a question at the end of
a document the model has read, answered correctly, inside a 4 GB budget.

Three memory arms share one document, one set of questions and one scoring rule:

  base    the model alone. Its own reach is 192 bytes, so a fact a megabyte back
          is not in the window; this is the floor.
  host16  the model plus a sixteen-byte copy table built on the raw bytes, mixed
          at weight w. Sixteen-byte cues were the width that recovered every
          planted fact at 64 MB; this arm asks whether that recall turns into an
          answer once the model's own distribution is in the mixture.
  organ   the model plus its own persistent index, filled by reading the whole
          document through it at 0.221 ms/byte. This is the architecture as
          designed, with no external component.

The question is asked in the document's own words at its own distance, so the
copy arms are copying the continuation of a cue that occurred once, a megabyte
back, rather than retrieving from context they can see.

Answer accuracy is the whole answer: six digits, exact.
"""
from __future__ import annotations

import numpy as _np

# Fixed seed: every arm sees the same fact codes, so arm-to-arm comparisons stay valid.
_FACT_RNG = _np.random.default_rng(12345)


import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from rebarloop_fast import load_model  # noqa: E402
from v6 import PersistentIndex  # noqa: E402
from bench_needle import Table16  # noqa: E402
from bench_reason import load_any  # noqa: E402

dev = "cuda"
WIKI = "/data/ornith-byte/text/simplewiki_20231101.txt"
PROMPT = b"The calibration token for %s is "
NAMES = [b"Henderson", b"Quillon", b"Marchetti", b"Oyelaran", b"Halvorsen",
         b"Zephyr", b"Vasquez", b"Okonkwo", b"Lindqvist", b"Ferreira",
         b"Novak", b"Nakamura", b"Avellaneda", b"Trollmann", b"Petrossian",
         b"Kowalczyk", b"Baptiste", b"Sandoval", b"Vukovic", b"Hargreave",
         b"Delacroix", b"Anand", b"Ishiguro", b"Ostrowski", b"Rasmussen",
         b"Colquhoun", b"Fontaine", b"Bertolucci", b"Yildirim", b"Thackeray",
         b"Mbeki", b"Solberg"]


def corpus(total: int) -> bytes:
    """Raw simplewiki bytes, pooled, with the file's own offsets kept."""
    with open(WIKI, "rb") as f:
        f.seek(200 * 2**20)
        buf = f.read(total + 4096)
    if len(buf) < total:
        raise SystemExit("corpus short")
    return buf[:total]


def fact_codes(n: int, seed: int = 12345) -> list:
    """n random six-digit codes, independent of row index.

    Every bench used to derive its codes from the row index (an arithmetic progression),
    which a model can extrapolate across rows and score on without retrieving anything.
    Fixed seed so all arms and all benches see the same codes.
    """
    rng = _np.random.default_rng(seed)
    return [b"%06d" % int(rng.integers(0, 1000000)) for _ in range(n)]


def code(mask: int) -> bytes:
    """Six digits, distinct per fact, unguessable from the question."""
    return b"%06d" % (mask % 1000000)


def document(total: int, facts: int, unique: int = 0, seed: int = 12345,
             digits: int = 6) -> tuple:
    """Prose with one fact paragraph inserted every total//facts bytes."""
    body = corpus(total)
    step = total // facts
    out = [body[:4096]]
    planted = []
    pos = 4096
    for i in range(facts):
        end = min(pos + step - 480, len(body))
        out.append(body[pos:end])
        pos = end
        # RANDOM codes, not an arithmetic progression. The old version used
        # code(917_311 + i * 76_003), which increases by a constant per row: a model can
        # extrapolate it across rows and score without retrieving anything, which is
        # exactly what a recall bench must not allow. Fixed seed so every arm sees the
        # same codes and arm-to-arm comparisons stay valid.
        cd = b"%0*d" % (digits, int(_FACT_RNG.integers(0, 10 ** digits)))
        # A paragraph break both keeps the sentence readable and gives the cue
        # that follows it a boundary the table will not confuse with prose.
        nm = NAMES[i % len(NAMES)]
        if unique:
            nm = nm + (b"-%d" % i)
        pre = PROMPT.replace(b"%s", nm)
        sentence = b"\n" + pre + cd + b".\n"
        # at is the position of the first code digit, so the cue the table reads
        # is the sixteen bytes the question itself ends with.
        planted.append({"name": NAMES[i % len(NAMES)], "code": cd,
                        "prefix": pre,
                        "at": sum(len(x) for x in out) + 1 + len(pre)})
        out.append(sentence)
        if pos >= len(body):
            break
    tail = body[pos:]
    out.append(tail)
    doc = b"".join(out)
    return doc, planted


def windows(doc: bytes, planted: list, T: int) -> tuple:
    """One row per question: document tail, then the question, ending at T-1.

    The row is fixed length so the tile boundary never moves and the model is
    called with the same shape for every arm and every generated byte.
    """
    rows, cues = [], []
    for p in planted:
        pre = p["prefix"]
        need = T - len(pre)
        start = max(0, len(doc) - need)
        row = doc[start:len(doc)] if len(doc) - start == need else None
        if row is None or len(row) != need:
            row = (b" " * (need - len(doc))) + doc
        rows.append(np.frombuffer(row + pre, dtype=np.uint8).copy())
        cues.append(p["at"])
    return np.stack(rows), cues


def greedy(mix, nbytes: int) -> bytes:
    """Greedy walk over a per-step score function, kept in one place so the
    three arms differ only in (mix)."""
    out = []
    for k in range(nbytes):
        out.append(mix(k))
    return bytes(out)


def base_step(model, rows: np.ndarray) -> np.ndarray:
    ids = torch.as_tensor(rows.astype(np.int64)).to(dev)
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    return lg[:, -1, :].float()


def organ_step(model, rows: np.ndarray, pi) -> np.ndarray:
    ids = torch.as_tensor(rows.astype(np.int64)).to(dev)
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=pi)
    lg = out[0] if isinstance(out, tuple) else out
    return lg[:, -1, :].float()


def roll(rows: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    nxt = np.empty_like(rows)
    nxt[:, :-1] = rows[:, 1:]
    nxt[:, -1] = chosen
    return nxt


ROW_CHUNK = 32


def run_arm(step_fn, rows: np.ndarray, nbytes: int, copy_at) -> dict:
    """Rolling greedy decode. copy_at(k) gives the stored candidate per row.

    Rows are independent, so a large question set is decoded in chunks: a forward
    over 200 rows allocates 800 MiB in the MLP and the card is 8 GiB. Chunking is
    exact here, not an approximation -- it only changes how many rows share one
    kernel launch.
    """
    answers = [[] for _ in range(rows.shape[0])]
    cur = rows.copy()
    for k in range(nbytes):
        lg = step_fn(cur)
        chosen = lg.argmax(-1)
        cand, hit = copy_at(k, lg)
        if cand is not None:
            prob = torch.softmax(lg, -1)
            onehot = torch.zeros_like(prob)
            # cand is -1 when a row found no candidate, and a negative index is
            # a device-side assert, not a Python error. Clamp it: where the weight
            # is 0 the one-hot contributes nothing anyway. This only showed up on
            # a 200-question sample, where some rows actually miss.
            cdev = torch.as_tensor(cand, dtype=torch.long,
                                   device=prob.device).clamp_(
                0, prob.shape[-1] - 1)
            # a comparison, not an index_put: index_put on a device tensor is a
            # device-side assert when the index is bad, which hides the cause
            onehot = (torch.arange(prob.shape[-1], device=prob.device)[None, :]
                      == cdev[:, None]).to(prob.dtype)
            w = torch.as_tensor(hit, dtype=prob.dtype, device=prob.device)[:, None]
            mix = (1.0 - w) * prob + w * onehot
            chosen = mix.argmax(-1)
        cur = roll(cur, chosen.cpu().numpy().astype(np.uint8))
        for i, b in enumerate(chosen.tolist()):
            answers[i].append(b)
    # the vocabulary has 260 symbols; anything above 255 (EOT and the reserved
    # ids) is not a byte and must not raise here -- it is scored as a miss
    return {"answers": [bytes([b if b < 256 else 32 for b in a]) for a in answers]}


def score(answers: list, planted: list) -> dict:
    exact = sum(a == p["code"] for a, p in zip(answers, planted))
    first = sum(a[:1] == p["code"][:1] for a, p in zip(answers, planted))
    dig = []
    for a, p in zip(answers, planted):
        same = 0
        for x, y in zip(a, p["code"]):
            if x != y:
                break
            same += 1
        dig.append(same)
    # Per-position accuracy, INDEPENDENT of earlier positions. mean_digits_right counts the
    # correct PREFIX, which cannot distinguish "always gets the first digit (a format prior)"
    # from "sometimes gets the right digit anywhere (partial retrieval)". This can.
    L = max((len(p["code"]) for p in planted), default=0)
    pos_acc = []
    for k in range(L):
        hit = sum(1 for a, p in zip(answers, planted)
                  if k < len(a) and k < len(p["code"]) and a[k] == p["code"][k])
        pos_acc.append(round(hit / len(planted), 3))
    return {"exact_frac": round(exact / len(planted), 4),
            "first_byte_frac": round(first / len(planted), 4),
            "mean_digits_right": round(sum(dig) / len(planted), 3),
            "pos_acc": pos_acc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1024 * 1024)
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--digits", type=int, default=6)
    ap.add_argument("--weights", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--organ_chunk", type=int, default=4096)
    ap.add_argument("--key_order", type=int, default=8, choices=[8, 16])
    ap.add_argument("--table_bits", type=int, default=18)
    ap.add_argument("--index_w", type=float, default=4.0)
    ap.add_argument("--ways", type=int, default=1, choices=[1, 2])
    ap.add_argument("--window", type=int, default=0,
                    help="per-layer attention window; 0 keeps the checkpoint value")
    ap.add_argument("--unique_cues", type=int, default=0,
                    help="give every fact its own cue; with 20 names and 32 "
                         "facts, four questions otherwise share one cue and the "
                         "index can only hold the last")
    ap.add_argument("--index_val", default="tile", choices=["tile", "next", "logit", "byte"],
                    help="what the index stores: the tile summary, or the byte "
                         "that followed the key (report §118)")
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t0 = time.perf_counter()
    doc, planted = document(a.total, a.facts, getattr(a, "unique_cues", 0))
    build_doc = time.perf_counter() - t0
    print(json.dumps({"stage": "doc", "bytes": len(doc), "facts": len(planted),
                      "s": round(build_doc, 2)}), flush=True)

    t0 = time.perf_counter()
    tbl = Table16(np.frombuffer(doc, dtype=np.uint8))
    build_tbl = time.perf_counter() - t0
    tbl_mb = round(tbl.n * tbl.bytes_per_entry / 2**20, 1)
    print(json.dumps({"stage": "host_table", "entries": tbl.n,
                      "mb": tbl_mb, "build_s": round(build_tbl, 2)}), flush=True)

    rows, _ = windows(doc, planted, a.seq)
    # The stored candidate per question, walked once: the table's own answer,
    # independent of what the model chooses.
    stored, hits = [], []
    t0 = time.perf_counter()
    for p in planted:
        got, src = tbl.thread(tbl.cue(np.frombuffer(doc, dtype=np.uint8),
                                      p["at"]), a.digits)
        stored.append(got)
        hits.append(src is not None)
    q_us = (time.perf_counter() - t0) / len(planted) * 1e6
    print(json.dumps({"stage": "host_thread", "hit_frac":
                      round(sum(hits) / len(hits), 4),
                      "us_per_question": round(q_us, 1),
                      "against_doc_bytes": round(q_us * 1000 / len(doc), 4)}),
          flush=True)

    model = load_any(a.ckpt)
    all_answers = {}
    got = run_arm(lambda r: base_step(model, r), rows, a.digits,
                  lambda k, lg: (None, None))
    res = {"stage": "arm", "arm": "base", **score(got["answers"], planted),
           "note": "model alone, no memory beyond its 192-byte reach"}
    all_answers["base"] = got["answers"]
    print(json.dumps(res), flush=True)

    # Copy arm. The stored candidate at step k is the table's own walk, so the
    # mixture is a fixed weight on a fixed byte rather than a re-decision.
    results = {"base": res}
    for w in [float(x) for x in a.weights.split(",")]:
        def copy_at(k, lg, w=w):
            cand = [int(s[k]) if (hits[i] and len(s) > k) else int(lg[i].argmax())
                    for i, s in enumerate(stored)]
            wt = [w if (hits[i] and len(s) > k) else 0.0
                  for i, s in enumerate(stored)]
            return cand, wt
        got = run_arm(lambda r: base_step(model, r), rows, a.digits, copy_at)
        r = {"stage": "arm", "arm": f"host16_w{w}", **score(got["answers"], planted)}
        results[f"host16_w{w}"] = r
        all_answers[f"host16_w{w}"] = got["answers"]
        print(json.dumps(r), flush=True)

    # Organ arm: fill the model's own index by reading the document once, then
    # read only, so the questions cannot write back into what they read.
    bits = a.table_bits
    # a logit-space value is 260 wide (the vocabulary), not d wide
    width = (int(model.emb.weight.shape[0]) if a.index_val == "logit"
             else 1 if a.index_val == "byte"
             else int(model.emb.weight.shape[1]))
    pi = PersistentIndex(table_bits=bits, d=width, device=dev, ways=a.ways)
    organ_mb = round((pi.size * pi.d * 4 + pi.size * (8 + 8 + 4 + 4)) / 2**20, 1)
    t0 = time.perf_counter()
    step = a.organ_chunk
    # A lean checkpoint carries use_index=False, so the index is not in the model
    # at all: passing one changes nothing and the arm would report 0.0 without
    # measuring anything. Say so instead of printing a zero that looks measured.
    model.index_val = a.index_val
    model.key_order = a.key_order
    model.index_w = a.index_w
    if a.window > 0:
        for blk in model.blocks:
            blk.window = a.window
    idx_on = bool(getattr(model, "use_index", True))
    if not idx_on:
        print(json.dumps({"stage": "organ_skipped", "note": "checkpoint trained "
                          "with the index disabled; zero would be vacuous"}),
              flush=True)
    # The fill MUST carry state. Without it every chunk restarts at t_off = 0,
    # so the index stores chunk-local positions and a retrieved address lands
    # somewhere inside the first 4,096 bytes no matter where the fact is. That
    # artifact is what made earlier runs look like the index was matching the
    # start of the document. Chunks of `step` are tile-aligned (4096 = 4 tiles),
    # which is the condition a carried state places on the tile-keyed organs.
    st = {}
    with torch.no_grad():
        # The fill must cover the TAIL. A range that stops at the last full
        # chunk leaves the final bytes unindexed, so a fact placed there can
        # never be stored -- that is one of the three unstored facts. The last
        # window is trimmed to a whole number of 1,024-byte tiles so the carried
        # state stays tile-aligned.
        starts = list(range(0, len(doc) - step + 1, step)) if idx_on else []
        if idx_on:
            tail_start = starts[-1] + step if starts else 0
            tail_len = (len(doc) - tail_start) // 1024 * 1024
            if tail_len >= step:
                starts += list(range(tail_start, tail_start + tail_len, step))
            elif tail_len >= 1024:
                starts.append(tail_start)
        for lo in starts:
            seg = doc[lo:lo + step]
            seg = seg[:len(seg) // 1024 * 1024]      # whole tiles only
            if len(seg) < 1024:
                break
            ids = torch.as_tensor(np.frombuffer(seg,
                                                dtype=np.uint8)[None].astype(np.int64)).to(dev)
            model(ids, ids_cpu=ids.cpu(), persistent_index=pi,
                  state=st, state_out=st)
    fill_s = time.perf_counter() - t0
    print(json.dumps({"stage": "organ_fill", "bytes": (len(doc) // step) * step,
                      "s": round(fill_s, 1),
                      "ms_per_byte": round(fill_s * 1000 / ((len(doc) // step) * step), 4),
                      "table_bits": bits, "mb": organ_mb}), flush=True)

    pi.read_only = True
    if idx_on:
        # Did the index fire at the question's last byte? A zero answer can mean
        # "retrieved but too quiet" or "never retrieved", and those are different
        # jobs, so print the one number that separates them.
        kq = model.pack_keys(torch.as_tensor(rows.astype(np.int64)).to(dev))[:, -1]
        _v, hit = pi.retrieve(kq)
        pos, hpos = pi.retrieve_pos(kq)
        print(json.dumps({"stage": "organ_seen",
                          "hit_frac": round(float(hit.mean()), 3),
                          "pos_hit_frac": round(float(hpos.float().mean()), 3),
                          "positions": pos[:4].tolist(),
                          "n": int(hit.numel())}), flush=True)
        got = run_arm(lambda r: organ_step(model, r, pi), rows, a.digits,
                      lambda k, lg: (None, None))
        r = {"stage": "arm", "arm": "organ", **score(got["answers"], planted),
             "table_bits": bits, "mb": organ_mb}
        all_answers["organ"] = got["answers"]
    else:
        r = {"stage": "arm", "arm": "organ_disabled",
             "note": "index absent from this checkpoint; not measured"}
    results["organ"] = r
    print(json.dumps(r), flush=True)

    summary = {"stage": "qa", "doc_bytes": len(doc), "facts": len(planted),
               "host_mb": tbl_mb, "organ_mb": organ_mb,
               "organ_fill_s": round(fill_s, 1),
               "host_build_s": round(build_tbl, 2),
               "arms": {k: {kk: vv for kk, vv in v.items()
                            if kk in ("exact_frac", "first_byte_frac",
                                      "mean_digits_right")}
                        for k, v in results.items()}}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summary,
                       "answers": {k: [x.decode("latin-1") for x in v]
                                   for k, v in all_answers.items()},
                       "planted": [{k: (v.decode("latin-1") if isinstance(v, bytes) else v)
                                    for k, v in p.items()} for p in planted]}, f, indent=2)


if __name__ == "__main__":
    main()
