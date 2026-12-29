"""Generate tagger training data with the local Dory 2.0 server (English only).

Dory writes the sentence and its span labels as JSON. Nothing Dory says is trusted:
every record goes through spec.check_record (span must occur in the text, no overlap,
label and asked_unit from the fixed sets). Rejected rows are counted and the run aborts
if too many are rejected. Wording styles are split: TRAIN_STYLES feed training, and
HELD_STYLES only go to the dev/test split, so evaluation uses wording the head never saw.

Usage: python3 gen_data.py --n 4000 --out data/nn_dates_train.jsonl --heldout-out data/nn_dates_heldout.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec import LABELS, UNITS, SpecError, check_record  # noqa: E402

DORY_URL = "http://127.0.0.1:8080/v1/chat/completions"

TRAIN_STYLES = [
    "casual text message", "work chat message", "customer support email",
    "short voice-assistant request", "personal diary line", "project status update",
    "forum question", "shopping list note",
]
HELD_STYLES = [
    "calendar invite description", "travel itinerary line", "medical intake note",
    "recipe step", "bug report sentence", "landlord letter",
]
SCENARIOS = [
    "a month plus day date (sometimes with year, sometimes day-first)",
    "a clock time (am/pm, bare hour, or 24h)",
    "a count of people or items written as a digit or a word",
    "a duration with a time unit (minutes, hours, days, weeks, months, years)",
    "a weekday, relative day word (today, tomorrow, the day before yesterday)",
    "a measurement with a non-time unit (km, kg, m, dollars)",
    "a question asking how many of one time unit, with another unit mentioned",
    "a sentence using the word may as a modal verb or the word market or a name",
]

PROMPT = """Write ONE English sentence in the style: {style}.
It must contain {scenario}.
Then label the spans. Labels: DATE (calendar dates, weekdays, relative day words incl. the whole expression),
TIME (clock times), NUM (numbers and number words that are counts or amounts), UNIT (time or measure unit words).
Spans must be exact copies of substrings of the sentence. Do not label words that are not dates/times/numbers/units.
asked_unit: if the sentence is a question about how many of a unit, the unit asked for
(one of: second, minute, hour, day, week, month, year, other); otherwise none.
Answer with JSON only: {{"text": "...", "spans": [{{"text": "...", "label": "DATE|TIME|NUM|UNIT"}}], "asked_unit": "..."}}"""


def ask_dory(prompt: str, url: str, seed: int) -> str:
    body = json.dumps({
        "model": "dory", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 200, "temperature": 0.9, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.load(resp)
    return str(data["choices"][0]["message"].get("content") or "")


def parse_json_object(raw: str) -> dict:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise SpecError("no JSON object in reply")
    return json.loads(raw[start:end + 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="total records requested")
    ap.add_argument("--heldout-frac", type=float, default=0.2, help="share written with HELD_STYLES")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout-out", required=True)
    ap.add_argument("--url", default=DORY_URL)
    ap.add_argument("--max-reject", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    # Fail loudly before doing any work if the Dory server is not up.
    try:
        urllib.request.urlopen(args.url.rsplit("/v1/", 1)[0] + "/health", timeout=5).close()
    except OSError as exc:
        raise SystemExit(f"Dory server not reachable at {args.url}: {exc}")

    # rows go to disk as they are kept, so a run that dies keeps them and the next one adds to them
    seen_text, have = set(), 0
    for path in (args.out, args.heldout_out):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as done:
                for line in done:
                    seen_text.add(json.loads(line)["text"])
                    have += 1
    rng = random.Random(args.seed + have)          # the same seed would ask the same prompts again

    def one():
        held = rng.random() < args.heldout_frac
        style = rng.choice(HELD_STYLES if held else TRAIN_STYLES)
        prompt = PROMPT.format(style=style, scenario=rng.choice(SCENARIOS))
        return held, style, prompt, rng.randrange(1 << 30)

    rejected, tries, late, start = 0, 0, 0, have
    why = collections.Counter()
    with open(args.out, "a", encoding="utf-8") as tr, open(args.heldout_out, "a", encoding="utf-8") as ho, \
            ThreadPoolExecutor(args.workers) as pool:
        running = {}
        while have < args.n:
            while len(running) < args.workers:
                held, style, prompt, seed = one()
                running[pool.submit(ask_dory, prompt, args.url, seed)] = (held, style)
            for job in wait(running, return_when=FIRST_COMPLETED).done:
                held, style = running.pop(job)
                tries += 1
                try:
                    reply = parse_json_object(job.result())
                    late = 0
                    reply["asked_unit"] = reply.get("asked_unit") or "none"  # Dory writes null or "" for none
                    rec = check_record(reply)
                    if rec["text"] in seen_text:
                        raise SpecError("duplicate text")
                    if any(sp["label"] not in LABELS for sp in rec["spans"]):
                        raise SpecError("bad label")
                except OSError as exc:              # timeout or dropped connection; a dead server ends it
                    late += 1
                    print(f"request failed, {type(exc).__name__} ({late} in a row)", file=sys.stderr, flush=True)
                    if late >= 3 * args.workers:
                        raise SystemExit("Dory stopped answering")
                    time.sleep(10)                  # a restarting server is back within this budget
                    continue
                except (SpecError, ValueError, KeyError, TypeError) as exc:
                    rejected += 1
                    why[type(exc).__name__ + " " + str(exc).split(" in ")[0].split(" not ")[-1][:40]] += 1
                    if tries > 50 and rejected / tries > args.max_reject:
                        raise SystemExit(f"reject rate {rejected}/{tries} above {args.max_reject}; aborting {why.most_common(6)}")
                    continue
                if have >= args.n:
                    break
                seen_text.add(rec["text"])
                rec["style"] = style
                rec["split"] = "heldout" if held else "train"
                out = ho if held else tr
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                have += 1
    print(f"kept {have - start} new, {have} in all, rejected {rejected} of {tries} tries; units={UNITS}")


if __name__ == "__main__":
    main()
