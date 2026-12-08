"""Verify the recall-episode construction: the bug that cost two training runs."""
import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import recall_ep  # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


SEQ = 4096
prose = bytes((i * 37 + 11) % 200 + 32 for i in range(20000))
for i in (0, 7, 123):
    body, first = recall_ep.build(prose, i, SEQ)
    code = recall_ep.code_for(i)
    cue = recall_ep.CUE % i
    check(len(body) == SEQ, "episode must be exactly %d bytes, got %d" % (SEQ, len(body)))
    check(len(body) % 1024 == 0, "episode must be tile-aligned for the carried state")
    # the answer sits at the end and is predicted by the six preceding logit positions
    check(body[-len(code):] == code,
          "the last bytes must be the answer, got %r" % body[-12:])
    check(body[first - len(cue):first] == cue,
          "the cue must sit immediately before the answer")
    check(body[first:first + len(code)] == code,
          "first_target_index must point at the answer")
    # the planted copy is earlier in the episode
    planted_at = body.find(cue)
    check(0 <= planted_at < first - len(cue),
          "the fact must also appear earlier, at %d vs %d" % (planted_at, first))

# the loss positions: logits at i predict byte i+1
SEQ2 = 1024
body, first = recall_ep.build(prose, 3, SEQ2)
code = recall_ep.code_for(3)
n = len(code)
pred_positions = list(range(SEQ2 - n - 1, SEQ2 - 1))
check(pred_positions[0] == SEQ2 - n - 1,
      "the first predicting position must be T-n-1, got %d" % pred_positions[0])
for k, p in enumerate(pred_positions):
    check(body[p + 1] == code[k],
          "logit position %d must predict code byte %d" % (p, k))

# ---------------------------------------------- in-context sentence repetition
span = prose[500:560]
body, first = recall_ep.build_repeat(prose, span, SEQ)
check(len(body) == SEQ, "repetition episode must be exactly %d bytes, got %d" % (SEQ, len(body)))
check(len(body) % 1024 == 0, "repetition episode must be tile-aligned")
check(body[first:first + len(span)] == span, "the target span must sit at first_target_index")
check(body.find(span) < first, "the same span must also appear earlier, to be copied")
# the two occurrences must be SEPARATED by prose, or the model could copy locally
check(first - body.find(span) > 2 * len(span),
      "the two occurrences must be separated, gap %d vs span %d"
      % (first - body.find(span), len(span)))

# ------------------------------------------------ distractor haystack (2609.16183)
for nf in (2, 4, 8):
    hb, hfirst = recall_ep.build_haystack(prose, nf, SEQ2)
    check(len(hb) == SEQ2, "haystack must be exactly %d bytes, got %d" % (SEQ2, len(hb)))
    check(len(hb) % 1024 == 0, "haystack must be tile-aligned")
    codes = [recall_ep.code_for(i) for i in range(nf)]
    cues = [recall_ep.CUE % i for i in range(nf)]
    present = sum(1 for c in cues if c in hb)
    check(present == nf, "all %d facts must be present, found %d" % (nf, present))
    check(hb[hfirst:hfirst + 6] == codes[-1],
          "the queried fact must be the LAST one for n=%d" % nf)
    # the trainer derives its target from the episode, so this must always be six digits
    six = hb[hfirst:hfirst + 6]
    check(all(48 <= b <= 57 for b in six),
          "the target at first must be a 6-digit code, got %r" % six)
    check(hb[:hfirst].find(cues[-1]) >= 0,
          "the queried cue must also appear earlier, to be retrieved")
    # the distractor cues must be distinct from the queried one
    check(all(hb.find(c) >= 0 for c in cues[:-1]),
          "distractor facts must remain in the window for n=%d" % nf)

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
