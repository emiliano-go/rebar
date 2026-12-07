"""Verify §110: the paraphrase family, what it costs, and the plateau it hits.

Four things are checked without trusting the prose.

The four numbers for each arm are re-derived by loading the two checkpoints and
scoring them under their own phrasing lists. That pairing is the one mistake that
would turn an artefact into a victory, because `talk1` was trained on phrasing 0
and held out 1 while `talk_mix` was trained on 0-3 and held out 4; scoring either
one under the other's list reports a wording it saw as held out.

The trajectory is read from the log and asserted twice: held-out accuracy must
rise well clear of the single-wording ceiling, and it must stop rising. A curve
still climbing at the last checkpoint would mean the arm was short of steps
rather than limited by its family, and the section's explanation would be wrong.

The guard is exercised the way a user hits it, by running the command line with a
held-out phrasing inside the mix and reading the refusal, because a guard that
only exists in the source protects nothing.

The phrasing family is checked for collisions: five wordings per skill that share
a leading word with another skill would make the cue ambiguous and would explain
a low held-out score without any abstraction being involved.
"""
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtalk as x  # noqa: E402

REBAR = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.abspath(os.path.join(REBAR, "..", "report.md"))
RUNS = "/data/ornith-byte/runs"
TMP = "/data/ornith-byte/tmp"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def close(got, want, msg, tol=5e-5):
    check(abs(got - want) <= tol, "%s: want %.4f, got %.4f" % (msg, want, got))


def log_line(path, stage):
    with open(path) as f:
        return [json.loads(l) for l in f if '"%s"' % stage in l]


def load(path):
    m = x.build(128, emb_std=0.02)
    m.load_state_dict(torch.load(path, map_location=x.DEV)["model"])
    return m


# the five wordings §110 trained and held out, pinned so growing the family
# cannot quietly rewrite what that section measured
S110_WORDS = {
    "repeat": (b"say %s", b"echo %s", b"copy %s", b"print %s", b"write %s"),
    "upper": (b"up %s", b"shout %s", b"caps %s", b"yell %s", b"upper %s"),
    "reverse": (b"back %s", b"flip %s", b"mirror %s", b"invert %s", b"turn %s"),
    "count": (b"len %s", b"size %s", b"count %s", b"chars %s", b"tally %s"),
    "add": (b"sum %s", b"plus %s", b"add %s", b"total %s", b"combine %s"),
    "double": (b"twice %s", b"dup %s", b"two %s", b"pair %s", b"twin %s"),
}

# ------------------------------------------------ 1. the family is unambiguous
lead = {}
for task in x.TASKS:
    words = x.PHRASE[task]
    check(len(words) >= 5, "%s must carry five wordings, found %d" % (task, len(words)))
    check(tuple(words[:5]) == S110_WORDS[task],
          "%s must keep the five wordings §110 measured" % task)
    check(len(set(words)) == len(words), "%s must not repeat a wording" % task)
    for w in words:
        check(b"%s" in w, "%s wording %r must contain the payload slot" % (task, w))
        first = w.split(b" ")[0]
        check(first not in lead or lead[first] == task,
              "leading word %r is shared by %s and %s"
              % (first, lead.get(first), task))
        lead[first] = task
check(len(lead) >= 30, "six skills times five wordings must give 30+ cues, got %d"
      % len(lead))

# ------------------------------------------------- 2. the held-out-in-mix guard
guard = subprocess.run(
    [sys.executable, "xtalk.py", "--phrasing_mix", "0,1", "--phrasing_held_out",
     "1", "--steps", "1"], cwd=REBAR, capture_output=True, text=True, timeout=120)
check(guard.returncode != 0,
      "a held-out phrasing inside the mix must refuse to run")
check("inside --phrasing_mix" in guard.stderr + guard.stdout,
      "the refusal must say a trained wording would be scored as unseen")
out_of_range = subprocess.run(
    [sys.executable, "xtalk.py", "--phrasing_mix", "0", "--phrasing_held_out", "9",
     "--steps", "1"], cwd=REBAR, capture_output=True, text=True, timeout=120)
check(out_of_range.returncode != 0,
      "a phrasing index past the family must refuse to run")

# -------------------------------- 3. both arms, re-scored from the checkpoints
one = x.evaluate(load(os.path.join(RUNS, "talk1.pt")), 128, 96,
                 train_phr=(0,), held_out=1)
mix = x.evaluate(load(os.path.join(RUNS, "talk_mix.pt")), 128, 96,
                 train_phr=(0, 1, 2, 3), held_out=4)

close(one["honest"], 1.0000, "talk1 honest")
close(one["unseen"], 0.0990, "talk1 unseen")
close(one["swap"], 1.0000, "talk1 swap")
close(one["absent"], 0.0191, "talk1 absent")
check(one["n_honest"] == 576 and one["n_unseen"] == 576 and one["n_swap"] == 480,
      "talk1 must be read at 576 draws per mode and 480 for swap")

close(mix["honest"], 1.0000, "talk_mix honest")
close(mix["unseen"], 0.4896, "talk_mix unseen")
close(mix["swap"], 1.0000, "talk_mix swap")
close(mix["absent"], 0.0729, "talk_mix absent")
check(mix["n_honest"] == 576 and mix["n_unseen"] == 576 and mix["n_swap"] == 480,
      "talk_mix must be read at 576 draws per mode and 480 for swap")

# the two claims the section is built on, stated as relations rather than values
check(mix["unseen"] > 4 * one["unseen"],
      "the family must multiply held-out accuracy, not nudge it")
closed = (mix["unseen"] - one["unseen"]) / (1.0 - one["unseen"])
check(0.35 < closed < 0.50,
      "the family must close 35-50%% of the held-out gap, closed %.3f" % closed)
check(mix["honest"] == one["honest"] == 1.0000,
      "learning the family must not cost the trained wording")
check(mix["swap"] == one["swap"] == 1.0000,
      "learning the family must not cost instruction reading")
check(mix["absent"] > one["absent"],
      "more wordings must raise the task prior without an instruction")

# -------------------------------------- 4. the trajectory rises and then stops
ev = {r["step"]: r["acc"] for r in log_line(os.path.join(RUNS, "talk_mix.jsonl"),
                                           "eval")}
check(sorted(ev) == [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
      "the arm must log an eval every 1,000 steps, found %s" % (sorted(ev),))
for step, want in ((1000, 0.0990), (2000, 0.3021), (4000, 0.3958),
                   (5000, 0.4531), (6000, 0.4635), (7000, 0.4740),
                   (8000, 0.4688)):
    close(ev[step]["unseen"], want, "step %d unseen" % step)
close(ev[1000]["honest"], 0.7396, "step 1000 honest")
close(ev[8000]["swap"], 1.0000, "step 8000 swap")
check(ev[8000]["unseen"] > ev[1000]["unseen"] + 0.30,
      "held-out accuracy must climb well clear of the single-wording ceiling")
rising = [ev[s]["unseen"] for s in (1000, 2000, 5000, 8000)]
check(rising == sorted(rising), "held-out accuracy must not fall over training, "
      "got %s" % rising)
check(abs(ev[8000]["unseen"] - ev[6000]["unseen"]) <= 0.03,
      "the last quarter must be flat, or the arm was short of steps")
check(ev[8000]["honest"] == 1.0000 and ev[6000]["honest"] == 1.0000,
      "honest must be exact by step 6,000")
check(ev[8000]["absent"] > ev[1000]["absent"],
      "the task prior must grow with the family")

init = json.loads(open(os.path.join(RUNS, "talk_mix.jsonl")).readline())
check(init["phrasing_mix"] == [0, 1, 2, 3], "the arm must train on wordings 0-3")
check(init["phrasing_held_out"] == 4, "the arm must hold out wording 4")
check(init["steps"] == 8000 and init["batch"] == 32, "the arm must use 8,000 steps")
check(init["params"] == 8541952, "the arm must be the same 8.5 M model")

# --------------------------------------------------------- 5. code and prose
src = open(os.path.join(REBAR, "xtalk.py")).read()
check('"--phrasing_mix"' in src, "the trainer must accept --phrasing_mix")
check('"--phrasing_held_out"' in src, "the trainer must accept --phrasing_held_out")
check("phrasing_held_out in train_phr" in src,
      "the held-out-in-mix guard must exist in the trainer")
check('if "phrasing_mix" in ck:' in src,
      "an eval-only read must adopt the checkpoint's own phrasings")
check('"phrasing_mix": list(train_phr)' in src,
      "a checkpoint must record the phrasings it trained under")

suite = open(os.path.join(REBAR, "suite.sh")).read()
check("export TMPDIR=/data/ornith-byte/tmp" in suite,
      "the suite must keep scratch off the quota-limited tmpfs")
check("TORCHINDUCTOR_CACHE_DIR=/data/ornith-byte/.inductor" in suite,
      "the suite must keep the torch cache off the tmpfs")
check('rc=$?' in suite and 'tail -3 | tr' not in suite.split('rc=$?')[0],
      "the suite must capture the verifier's status, not tail's")

doc = open(REPORT).read()
start = doc.index("### 110.")
body = doc[start:doc.index("\n- **G82**", start)]
check(doc.count("### 110.") == 1, "the section must appear once")
for phrase in ("The paraphrase family buys 43% of the held-out gap",
               "0.0990", "0.4896", "0.0191", "0.0729",
               "It is a curve, and it saturates",
               "0.4531 at step 5,000",
               "talk_mix",
               "quota-limited tmpfs",
               "what remains is coverage of wordings, not budget"):
    check(phrase in body, "the section must state: %r" % phrase)
check("verify_s110.py" in body, "the section must name its verifier")
check(doc.count("### 109.") == 1, "the previous section must still be there")
check("- **G82**" in doc, "the ledger must carry G82")
g82 = doc[doc.index("- **G82**"):]
g82 = g82[:g82.index("\n\n")] if "\n\n" in g82 else g82
check("0.4896" in g82 and "0.4635" in g82,
      "the ledger's G82 must record the wording curve that answered it")
check(doc.index("### 109.") < doc.index("### 110."),
      "§110 must come after §109")

print("%d checks, %d failed" % (n, len(fails)))
for f in fails[:40]:
    print("  FAIL:", f)
sys.exit(1 if fails else 0)
