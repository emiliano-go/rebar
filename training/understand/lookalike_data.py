"""Messages in the middle of a chat, over small sets of tools that look alike, for the call head:
which of them the message asks for, and what it leaves unsaid. Local Dory invents the program and
words the messages; code decides beforehand what each message asks for. One is kept only when two
blind readings, the tools in another order each time, find the same.

    python -m training.understand.lookalike_data --out FILE --hours 1 --server URL --avoid TEST...

Rows have the shape of call_data. Function names of the BFCL sets are thrown out.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
from pathlib import Path

from training.understand import gaps_data as g
from training.understand.call_data import benchmark_marks, locate
from training.understand.meaning_data import STYLES, plain

FIELDS = ["a choir", "a bakery", "an animal shelter", "a chess club", "a theatre", "a greenhouse", "a print shop", "a ski school",
          "a museum archive", "a fishing port", "a recording studio", "a food bank", "a bus depot", "a dance school", "a vineyard",
          "a dental lab", "a film festival", "a bike workshop", "a seed bank", "a radio station", "a translation bureau", "a swimming pool",
          "a wood workshop", "a wedding planner", "a language school", "a scout group", "a tailor", "an observatory", "a cheese dairy",
          "a climbing gym", "a flower market", "a taxi company", "a notary", "a puppet theatre", "a weather station", "a car park",
          "a laundry", "a youth hostel", "an art auction", "a parcel office", "a game studio", "a dog groomer", "a brewery", "a clinic"]
HELD = {"a brewery", "a clinic", "an art auction", "a youth hostel"}       # never trained on: the exam's
KINDS = {"pointed": 5, "stated": 3, "two": 3, "remark": 2, "beyond": 1}     # how often each is asked for
TOOLS = 5


def toolkit(field: str, rng: random.Random) -> list[dict]:
    """Five functions over one kind of entry, most of them wanting the same thing."""
    said = g.chat("You design small programming interfaces. You answer with JSON only.",
                  f"Invent {TOOLS} functions of a program for {field}. All work on ONE kind of entry that this place really handles "
                  f"(pick an unusual one, not the obvious). One function makes a new entry; the others do clearly different things to an "
                  f"existing entry and need its id. Style of names: {rng.choice(['snake_case', 'camelCase', 'one or two short words in snake_case'])}. "
                  'Answer as a JSON list: [{"name": "...", "description": "one sentence", "params": [{"name": "...", "type": "str|int|float", '
                  '"description": "short", "optional": false}]}]. At most 3 parameters each.', temperature=1.0, tokens=900)
    found = re.search(r"\[.*\]", said, re.S)
    try:
        tools = json.loads(found.group()) if found else []
        tools = [{"name": str(t["name"]), "description": str(t["description"]), "params": [
            {"name": str(p["name"]), "type": p["type"] if p["type"] in ("str", "int", "float") else "str",
             "description": str(p.get("description", "")), "optional": bool(p.get("optional"))} for p in t["params"]]} for t in tools]
    except (ValueError, KeyError, TypeError):
        return []
    names = {t["name"] for t in tools}
    ids = [p["name"] for t in tools for p in t["params"] if p["name"].lower().endswith("id")]
    return tools if len(tools) == len(names) == TOOLS and ids and ids.count(max(ids, key=ids.count)) >= 3 else []


def reads(menu_of: list[dict], lead: str, text: str) -> set[str] | None:
    """The functions a reader who was told nothing would run for it."""
    menu = "\n".join(f"{i}. {t['name']}: {t['description']}" for i, t in enumerate(menu_of, 1))
    said = g.chat("You read one message to a program and say which of its functions must run to do exactly what was asked, nothing more. "
                  "Answer with the numbers only, or 0 for none.", f"{lead}The person typed: \"{text}\"\nFunctions:\n{menu}", temperature=0.0, tokens=12)
    if not re.fullmatch(r"[\d\s,.and]+", said.strip()):
        return None
    numbers = {int(n) for n in re.findall(r"\d+", said)} - {0}
    return {menu_of[n - 1]["name"] for n in numbers} if all(n <= len(menu_of) for n in numbers) else None


def spans(tool: dict, lead: str, text: str, unsaid: set[str]) -> list | None:
    """[tool, param, start, end, 1] for each parameter; -1 for one the message does not say."""
    out = []
    for p in tool["params"]:
        said = g.chat("You copy words out of a message. Answer with the exact words only, or NONE.",
                      f"{lead}The person typed: \"{text}\"\nWhich words of this message give the {p['name'].replace('_', ' ')} "
                      f"({p['description']}) for {tool['name']}?", temperature=0.0, tokens=30).strip().strip("\"'.")
        if said.upper() == "NONE":
            out.append([tool["name"], p["name"], -1, -1, 1])
        elif p["name"] in unsaid:
            return None         # it was to be left out, and a reader finds it
        elif (at := locate(said, text)) is not None:
            out.append([tool["name"], p["name"], *at, 1])
    return out


def make(job) -> list[dict]:
    field, seed, banned = job
    rng = random.Random(seed)
    tools = toolkit(field, rng)
    if not tools or any(t["name"].lower() in banned for t in tools):
        return []
    ids = [p["name"] for t in tools for p in t["params"] if p["name"].lower().endswith("id")]
    the_id = max(ids, key=ids.count)
    on_it = [t for t in tools if any(p["name"] == the_id for p in t["params"])]
    out = []
    for kind in rng.choices(list(KINDS), KINDS.values(), k=8):
        before = rng.choice(tools)
        lead = f"The program has just run {before['name']} ({before['description']}) for this person.\n"
        wanted = rng.sample(on_it, 2) if kind == "two" else [rng.choice(on_it)] if kind in ("pointed", "stated") else []
        does = " and also ".join(f"wants this done: {t['description']}" for t in wanted)
        how = {"pointed": f"{does} They mean the entry of a moment ago: they do NOT give its id, they only point at it in their own way, "
                          "or leave it out altogether",
               "stated": f"{does} They name the entry by its id, an invented one",
               "two": f"{does} Both in the one message, about the entry of a moment ago, without giving its id",
               "remark": "says something about what just happened, thanks or comments, and asks for NOTHING to be done",
               "beyond": f"asks for something that has to do with {field} and that NONE of these does: " + "; ".join(t["description"] for t in tools)}[kind]
        got = g.lines(g.chat("You write what a person TYPES TO a program. One message per line, no numbering, never answer, never write function names.",
                             f"{lead}Write 6 very different messages. In each the person {how}. Write them {rng.choice(STYLES)}. No placeholders."))
        want = {t["name"] for t in wanted}
        for text in dict.fromkeys(got):
            if not 2 <= len(text) <= 240 or re.search(r"[\[\]{}<>]", text) or any(t["name"] in text for t in tools):
                continue
            if any(reads(rng.sample(tools, len(tools)), lead, text) != want for _ in range(2)):
                continue
            values = [spans(t, lead, text, {the_id} if kind in ("pointed", "two") else set()) for t in wanted]
            if any(v is None for v in values):
                continue
            if kind == "stated" and not any(v[1] == the_id and v[2] >= 0 for v in values[0]):
                continue
            out.append({"text": text, "tools": rng.sample(tools, len(tools)), "called": sorted(want), "values": sum(values, []),
                        "kind": kind, "field": field, "held": field in HELD})
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=1)
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[])
    a = args.parse_args()
    g.SERVER = a.server
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    banned = benchmark_marks()[1]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seen, first = {plain(r["text"]) for r in done}, max((r["seed"] for r in done), default=0) + 1
    end, seed = time.time() + 3600 * a.hours, first
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as pool:
        while time.time() < end:
            jobs = [(random.Random(s).choice(FIELDS), s, banned) for s in range(seed, seed + 8)]
            seed += 8
            work = {pool.submit(make, job): job for job in jobs}
            for ready in cf.as_completed(work):
                job, rows = work[ready], ready.result()
                for r in rows:
                    key = plain(r["text"])
                    if key in seen or len(key.split()) > 3 and key in tests:
                        continue
                    seen.add(key)
                    fh.write(json.dumps({**r, "job": f"look-{job[1]}", "seed": job[1]}) + "\n")
                fh.flush()
            print(f"== {time.strftime('%T')} sets to {seed - 1} kept {len(seen)}", flush=True)


if __name__ == "__main__":
    main()
