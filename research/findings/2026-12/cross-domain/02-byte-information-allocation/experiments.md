# Experiments

## Hypothesis
At 3.08M parameters, byte-level Rebar benefits more from boundary-gated compute and
a local-global layer schedule than from additional parameters, and the benefit shows
up on exact-string tasks (BFCL arguments, LME entity strings) before it shows up on
perplexity.

## Test plan on Rebar
- Datasets: BFCL v3 (argument exactness), LME (entity/date strings), a held-out
  byte-level validation corpus, plus a synthetic copy/segmentation task.
- Arms: (a) baseline; (b) +hash n-gram embeddings; (c) +boundary mask gating;
  (d) +25% pooled middle layers; (e) all three; (f) parameter-matched baseline
  (wider MLP instead).
- Metrics: bits-per-byte on held-out text; BFCL argument accuracy; LME EM; tokens/s
  on CPU (Rebar is CPU-served in this scan).
- Controls: equal FLOPs and equal parameters reported separately; same data order;
  boundary mask ablated to all-ones.
- Leakage: the byte corpus split is by document, not by chunk; BFCL prompts are
  taken from the official harness only.
- Kill criterion: if (e) does not beat (f) at equal FLOPs on BPB, the byte-specific
  mechanisms are not paying for themselves.

## Executed CPU experiment (E3)
Command: `python3 e3_byte_boundary.py` (stdlib + numpy; no model training).
Setup: order-3 byte n-gram with add-0.5 smoothing over 40 Rebar markdown documents,
80/20 document-order split, 137,646 held-out bytes. Classes are assigned per byte:
word-start (alnum preceded by non-alnum), word-internal (alnum preceded by alnum),
space, punctuation/other.

Results:

| class | share of bytes | mean NLL (bits) | share of total loss |
|---|---|---|---|
| word-start | 14.9% | 5.19 | 22.0% |
| word-internal | 56.6% | 3.12 | 50.3% |
| space | 13.1% | 2.15 | 8.1% |
| punct/other | 15.4% | 4.46 | 19.6% |

Overall mean NLL 3.507 bits/byte. Top 5% / 10% / 25% of bytes carry 12.2% / 23.5% /
49.4% of total loss.

Interpretation: boundary positions are measurably harder per byte (5.19 vs 3.12
bits), which supports a boundary-gated compute mask, but this weak n-gram does not
reproduce the extreme concentration claimed for a trained byte LM. The experiment
is a lower bound on the signal, not a confirmation of the magnitude.

Limitations: n-gram model, single corpus, no attention, no learned segmentation.

## Script
See the session log for `e3_byte_boundary.py`; it is 25 lines of stdlib
(`collections.defaultdict`, `math.log2`) plus numpy for the summary statistics.

## Script
```python
import glob, math, collections, random
files = sorted(glob.glob("/home/eclipse/Documents/GitHub/rebar/docs/**/*.md", recursive=True))[:40] or \
        sorted(glob.glob("/home/eclipse/Documents/GitHub/rebar/*.md"))
text = "\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files)
data = text.encode("utf-8")
cut = int(0.8 * len(data)); train, test = data[:cut], data[cut:]
order, alpha = 3, 0.5
counts = collections.defaultdict(lambda: collections.defaultdict(int))
for i in range(order, len(train)):
    ctx = bytes(train[i-order:i]); counts[ctx][train[i]] += 1
V = 256
def nll(b, ctx):
    c = counts.get(ctx);
    if not c: return math.log2(V)
    tot = sum(c.values()) + alpha * V
    return -math.log2((c.get(b, 0) + alpha) / tot)
losses, classes = [], []
for i in range(order, len(test)):
    b, prev = test[i], test[i-1]
    losses.append(nll(b, bytes(test[i-order:i])))
    alnum = lambda x: (48 <= x <= 57) or (65 <= x <= 90) or (97 <= x <= 122)
    if alnum(b): classes.append("word-start" if not alnum(prev) else "word-internal")
    elif b == 32: classes.append("space")
    else: classes.append("punct/other")
losses = __import__("numpy").array(losses)
for c in ["word-start", "word-internal", "space", "punct/other"]:
    m = __import__("numpy").array(classes) == c
    print(f"{c:14s} bytes={m.mean()*100:5.1f}%  mean_NLL={losses[m].mean():5.2f} bits  loss_share={losses[m].sum()/losses.sum()*100:5.1f}%")
s = __import__("numpy").sort(losses)[::-1]
for frac in (0.05, 0.10, 0.25):
    k = int(frac * len(s)); print(f"top {int(frac*100)}% bytes carry {s[:k].sum()/s.sum()*100:.1f}% of total loss")
print(f"overall mean NLL {losses.mean():.3f} bits/byte over {len(losses)} test bytes from {len(files)} files")
```
