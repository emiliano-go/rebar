"""Train the step head (organ/graph/step_head.py): one plain encoder that only points.

    python -m training.step.train --worlds FILE --steps 9000 --out SCRATCH

Starts from the call head's encoder. Whatever does not fit the head's length is no example: nothing
is cut. Writes to SCRATCH only; installing is done by hand, after the exam."""
from __future__ import annotations

import argparse
import itertools
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from model import rust_encoder
from organ.graph import step_head
from training import guard, rust_fit
from training.decision import toolace
from training.step import open_data, worlds as made
from training.step.rows import Row, rows
from training.understand.batches import token_span

CALL = step_head.FOLDER.parent / "call"
PLAIN = step_head.FOLDER.parent / "next_step"       # an export of the same plain encoder, to write into
MIX = {"step": 8, "end": 5, "value": 11, "absent": 5, "sum": 1, "figure": 2, "link": 4, "nolink": 2, "check": 5, "fault": 6}      # of each kind in one batch


class Coder:
    def __init__(self) -> None:
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(CALL / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()

    def __call__(self, row: Row) -> tuple[dict, tuple[int, int]] | None:
        e = self.tok.encode(row.first, row.second)
        if len(e.ids) > step_head.LENGTH:
            return None
        at = token_span(e.offsets, e.sequence_ids, row.start, row.end) if row.end else (0, 0)
        if row.end and at == (0, 0):
            return None
        return {"i": e.ids, "t": e.type_ids, "s": [int(s == 1) for s in e.sequence_ids]}, at


def gather(worlds: Path | None, single: int, glaive: int, rng: random.Random) -> dict[str, dict[str, list[Row]]]:
    """source -> kind -> rows"""
    sources = {"single": itertools.islice(open_data.single("xlam_train.jsonl"), single),
               "real": itertools.chain(open_data.chats(False), open_data.chats(False, glaive=glaive) if glaive else ())}
    if worlds:
        sources["worlds"] = ((r["tools"], r["turns"]) for r in made.read(worlds) if not r["held"])
    out = {}
    for name, chats in sources.items():
        kinds: dict[str, list[Row]] = {k: [] for k in MIX}
        others: list[dict] = []
        past: list = []
        for tools, turns in chats:
            if name == "real" and not any(d.back is not None for t in turns for d in t.steps) and rng.random() < 0.8:
                continue
            for r in rows(tools, turns, rng, others[-40:], past[-60:]):
                kinds[r.kind].append(r)
            past += [t for t in turns if t.steps and all(d.back is not None for d in t.steps)]
            others += [t for t in tools if len(others) < 4000]
        out[name] = kinds
        print("== rows", name, {k: len(v) for k, v in kinds.items()}, flush=True)
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--worlds", type=Path)
    args.add_argument("--steps", type=int, default=9000)
    args.add_argument("--single", type=int, default=30000)
    args.add_argument("--glaive", type=int, default=15000)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--start", type=Path, help="a scratch folder of an earlier run to go on from")
    a = args.parse_args()
    rng, coder = random.Random(4), Coder()
    here = Path(__file__).parent
    guard.start("step", [x for x in (a.worlds, open_data.XLAM / "xlam_train.jsonl", toolace.PATH, a.glaive and toolace.GLAIVE) if x],
                [here / x for x in ("train.py", "rows.py", "worlds.py", "open_data.py")])
    data = gather(a.worlds, a.single, a.glaive, rng)
    share = {"single": 3, "real": 2, "worlds": 4}
    mix = {k: n for k, n in MIX.items() if any(d[k] for d in data.values())}
    names = [n for n in data for _ in range(share[n])]
    lost: Counter = Counter()

    def batch():
        for _ in range(a.steps):
            got, gold = [], []
            for kind, many in mix.items():
                left = many
                while left:
                    pool = data["worlds" if kind in ("sum", "figure") else rng.choice(names)][kind]
                    coded = coder(rng.choice(pool)) if pool else None
                    if coded is None:
                        lost[kind] += 1
                        continue
                    got.append(coded[0])
                    gold.append(coded[1])
                    left -= 1
            # alike lengths side by side: the trainer takes a batch in pieces, padded to the longest
            order = sorted(range(len(got)), key=lambda i: len(got[i]["i"]))
            yield [{"kind": "spans", "rows": [got[i] for i in order], "gold": [gold[i] for i in order]}]
    if a.start:
        state = rust_fit.from_serving(a.start / "models" / "step")
    else:
        state = {k: v for k, v in rust_fit.from_serving(CALL).items() if k.startswith("encoder.") or k.startswith("span.")}
    state = {k: np.asarray(v) for k, v in state.items()}
    state = rust_fit.fit(state, batch(), encoder_lr=5e-5, head_lr=1e-3, steps=a.steps, clip=1.0)
    print("== did not fit", dict(lost), flush=True)
    folder, export = a.out / "models" / "step", a.out / "onnx" / "step"
    shutil.copytree(PLAIN, folder, dirs_exist_ok=True)
    shutil.copytree(rust_encoder.ONNX_ROOT / PLAIN.name, export, dirs_exist_ok=True)
    (folder / "head.safetensors").unlink()
    rust_fit.save_serving(state, folder, onnx=export)
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
