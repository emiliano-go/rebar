"""Train the message-kind output beside the assistant-intent one, on the same encoder.

  python -m training.assistant.train_kind DORY.jsonl [DORY.jsonl ...] MASSIVE.jsonl CLINC.json OUT

OUT is a scratch folder: the served model is never written. The hand-written exam is only
measured here, after training; nothing is chosen by it.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from organ.graph.assistant_turn import FOLDER as MODEL, INTENTS
from organ.graph.message_kind import KINDS, MAX_TOKENS, words
from training import guard, rust_fit
from training.assistant import kind_exam
from training.assistant.train import PHRASES, noisy

# public intents whose meaning is one kind; the unclear ones (quirky, email, social, music taste) are left out
MASSIVE = {
    "change": "calendar_set calendar_remove lists_createoradd lists_remove alarm_set alarm_remove email_addcontact",
    "ask": "calendar_query lists_query alarm_query",
    "compute": "qa_maths",
    "lookup": "qa_factoid qa_definition news_query weather_query qa_stock cooking_recipe transport_traffic "
              "recommendation_events recommendation_locations",
    "clock": "datetime_query",
    "chat": "general_greet general_joke",
    "cannot": "play_music play_radio play_podcasts play_audiobook play_game iot_hue_lightoff iot_hue_lighton "
              "iot_hue_lightchange iot_hue_lightdim iot_hue_lightup iot_coffee iot_cleaning iot_wemo_on iot_wemo_off "
              "audio_volume_up audio_volume_down audio_volume_mute takeaway_order transport_taxi transport_ticket social_post",
}
CLINC = {       # its small talk, and the requests that need hands, money or a phone
    "chat": "greeting goodbye thank_you what_are_your_hobbies how_old_are_you are_you_a_bot what_can_i_ask_you "
            "what_is_your_name where_are_you_from who_made_you who_do_you_work_for do_you_have_pets tell_joke",
    "cannot": "transfer make_call text order order_checks pay_bill uber smart_home play_music next_song book_flight "
              "book_hotel restaurant_reservation freeze_account report_fraud share_location find_phone sync_device",
}
SAID = {"repeat": "repeat", "greeting": "greeting", "goodbye": "goodbye", "thank_you": "thanks"}    # theirs -> our intent
CAP = {"cannot": 40}
CLOCK = ("time", "date")
BATCH, EPOCHS = 32, 5


def gather(dory: list[Path], massive: Path, clinc: Path, rng: random.Random) -> list[tuple[str, str, str]]:
    """(message, the message before it, kind)"""
    out = []
    for line in (x for file in dory for x in file.read_text().splitlines()):
        row = json.loads(line)
        kind = row["kind"].removeprefix("follow:")
        for said in row["lines"]:
            before, mark, after = said.partition(">>")
            if row["about"] == "follow" and not mark:
                continue
            out.append(((after or before).strip(), before.strip() if mark else "", kind))
    kind_of = {name: kind for kind, names in MASSIVE.items() for name in names.split()}
    by_intent = defaultdict(list)
    for line in massive.read_text().splitlines():
        row = json.loads(line)
        if row["partition"] == "train" and row["intent"] in kind_of:
            by_intent[row["intent"]].append(re.sub(r"\b(?:olly|alexa)\b\s*", "", row["utt"]).strip())
    for intent, all_ in by_intent.items():
        kind = kind_of[intent]
        out += [(x, "", kind) for x in rng.sample(all_, min(len(all_), CAP.get(kind, 250))) if x]
    kind_of = {name: kind for kind, names in CLINC.items() for name in names.split()}
    by_intent.clear()
    for said, intent in json.loads(clinc.read_text())["train"]:
        by_intent[intent].append(said)
    for intent, kind in kind_of.items():
        out += [(x, "", kind) for x in rng.sample(by_intent[intent], min(len(by_intent[intent]), CAP.get(kind, 60)))]
    own = json.loads(PHRASES.read_text())
    for intent, all_ in own.items():
        if intent == "relative_day":        # only a date question makes "and tomorrow?" one too
            out += [(x, rng.choice(own[rng.choice(CLOCK)]), "clock") for x in all_]
        elif intent != "other":
            out += [(x, "", "clock" if intent in CLOCK else "chat") for x in all_]
    exam = {words(q) for q, _, _ in kind_exam.rows() + kind_exam.fresh() + kind_exam.named()}
    seen: dict[tuple[str, str], set] = defaultdict(set)
    for said, before, kind in out:
        seen[words(said), words(before) if before else ""].add(kind)
    # one wording under two kinds teaches nothing; an exam wording may not be learnt
    return [(s, b, next(iter(k))) for (s, b), k in seen.items() if len(k) == 1 and s not in exam]


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def report(name: str, state: dict, tokens, rows) -> None:
    chances = softmax(rust_fit.predict(state, [tokens.row(words(s), words(b) if b else None) for s, b, _ in rows], "kind"))
    right, sure, wrong = Counter(), Counter(), []
    for (said, before, kind), c in zip(rows, chances):
        got = KINDS[int(c.argmax())]
        right[kind] += got == kind
        sure[kind] += got == kind and c.max() >= 0.6
        if got != kind:
            wrong.append("%s -> %s %.2f | %s%s" % (kind, got, c.max(), before + " >> " if before else "", said))
    total = Counter(k for *_, k in rows)
    print("== %s %d/%d " % (name, sum(right.values()), len(rows)),
          " ".join("%s %d/%d" % (k, right[k], total[k]) for k in KINDS), flush=True)
    if name != "held":
        print("\n".join("   " + w for w in wrong), flush=True)


def main() -> None:
    *dory, massive, clinc, out = map(Path, sys.argv[1:])
    guard.start("kind", [*dory, massive, clinc, PHRASES], [__file__])
    rng, seed = random.Random(3), np.random.default_rng(3)
    rows = gather(dory, massive, clinc, rng)
    rng.shuffle(rows)
    held, train = rows[:len(rows) // 12], rows[len(rows) // 12:]
    count = Counter(k for *_, k in train)
    print("== TRAIN", dict(count), flush=True)
    weight = [float(np.sqrt(len(train) / (len(KINDS) * count[k]))) for k in KINDS]
    phrases = {k: list(dict.fromkeys(v)) for k, v in json.loads(PHRASES.read_text()).items()}
    for said, intent in json.loads(clinc.read_text())["train"]:
        if intent in SAID:
            phrases.setdefault(SAID[intent], []).append(said)
    new = {x.lower() for k in SAID.values() for x in phrases[k]}
    phrases["other"] = [x for x in phrases["other"] if x.lower() not in new]
    # records of the day are not questions about the clock
    phrases["other"] += [s for s, _, k in train if k in ("ask", "change", "compute", "lookup") and len(s.split()) <= 16][:4000]
    kept = {k: set(rng.sample(v, max(5, len(v) // 10))) for k, v in phrases.items()}
    intents = [(x, INTENTS.index(k)) for k, v in phrases.items() for x in v if x not in kept[k]]
    tally = Counter(y for _, y in intents)
    intent_weight = [float(np.sqrt(len(intents) / (len(INTENTS) * tally[i]))) for i in range(len(INTENTS))]
    tokens = rust_fit.Tokens(MAX_TOKENS)
    state = {**rust_fit.from_serving(MODEL), **rust_fit.new_head("kind", 384, len(KINDS), seed)}
    for name, fresh in rust_fit.new_head("intent", 384, len(INTENTS), seed).items():     # room for the intents added since
        fresh[:len(state[name])] = state[name]
        state[name] = fresh
    steps = EPOCHS * len(train) // BATCH
    others = [s for s, _, _ in train]

    def batches():
        for _ in range(steps):
            chunk = []
            for said, before, kind in rng.sample(train, BATCH):
                if not before and rng.random() < 0.4:       # what came before mostly has no bearing
                    before = rng.choice(others)
                chunk.append((tokens.row(words(noisy(said, rng)), words(before) if before else None), KINDS.index(kind)))
            part = rng.sample(intents, BATCH // 2)
            yield [{"kind": "class", "rows": [r for r, _ in chunk], "head": "kind", "gold": [y for _, y in chunk], "classes": weight},
                   {"kind": "class", "rows": [tokens.row(noisy(x, rng)) for x, _ in part], "head": "intent",
                    "gold": [y for _, y in part], "classes": intent_weight}]

    started = time.time()
    state = rust_fit.fit(state, batches(), encoder_lr=3e-5, head_lr=1e-3, steps=steps, weights=(1.0, 0.5))
    folder = rust_fit.publish(state, MODEL, out)
    print("== SAVED", folder, "%d steps %.0fs" % (steps, time.time() - started), flush=True)
    for k, items in kept.items():
        chances = softmax(rust_fit.predict(state, [tokens.row(x) for x in sorted(items)], "intent"))
        good = int(((chances.argmax(-1) == INTENTS.index(k)) & (chances.max(-1) >= 0.8)).sum())
        print("== intent %s %d/%d" % (k, good, len(items)), flush=True)
    report("held", state, tokens, held)
    report("exam", state, tokens, kind_exam.rows())
    report("fresh", state, tokens, kind_exam.fresh())
    report("named", state, tokens, kind_exam.named())


if __name__ == "__main__":
    main()
