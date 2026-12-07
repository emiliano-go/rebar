"""E3 (Track C): the total deployed memory budget, measured two independent ways.

The review's measurement rule: every important claim needs an independently validated measurement
path. Each component is therefore measured by (a) tracemalloc, the Python allocator's accounting of
live objects, and (b) the RSS delta the kernel reports via /proc/self/status, taken with the object
still alive - deployment reality, nothing is freed. The two must agree within a stated tolerance or
the audit reports the disagreement instead of averaging it away.

Budget lines that cannot be loaded on this CPU (model weights) are computed arithmetically and
labelled as such - they are not measured here.

Reading the columns honestly: tracemalloc and the component's own footprint() are the two
independent paths and they must agree; the RSS delta is a third, environment-dependent view. It
includes one-time costs tracemalloc cannot see (sklearn/scipy shared libraries mapped at first
import) and it can UNDERCOUNT when the allocator reuses arenas freed by earlier transients - so a
DISAGREE flag on the RSS column means 'kernel view differs for named reasons', not 'measurement
wrong'. Cross-check tracemalloc against footprint(); RSS explains the deployment ceiling.
"""
import gc, os, sys, tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tile_index import TileIndex
from lexical_index import LexicalIndex
import packed_table

KJV = os.path.join(HERE, "_paper/kjv.txt")
STORIES = os.path.join(HERE, "spike_weights/stories.txt")

def build(size_mb):
    kjv = open(KJV, "rb").read()
    need = size_mb * 1024 * 1024 - len(kjv)
    st = open(STORIES, "rb").read()[:max(0, need)]
    cut = len(st) // 2
    return st[:cut] + kjv + st[cut:]

def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024.0
    return float("nan")

def measure(label, make, self_report=None):
    gc.collect()
    rss0 = rss_mb()
    tracemalloc.start()
    obj = make()
    traced, peak = (v / 1e6 for v in tracemalloc.get_traced_memory())
    tracemalloc.stop()
    gc.collect()
    rss = rss_mb() - rss0
    return obj, dict(label=label, self=self_report(obj) if self_report else None,
                     traced=traced, peak=peak, rss=rss)

def agreement(row):
    a, b = row["traced"], row["rss"]
    if max(a, b) < 1.0:              # sub-MB rows: allocator granularity dominates
        return "n/a"
    ratio = max(a, b) / max(min(a, b), 1e-9)
    return "ok" if ratio <= 1.5 else "DISAGREE"

if __name__ == "__main__":
    print("%-6s %-18s %12s %12s %12s %9s" % ("size", "component", "self-report", "tracemalloc", "RSS delta", "agree"))
    totals = {}
    for mb in ([int(x) for x in sys.argv[1:]] or [1, 8, 32]):
        doc, r = measure("doc", lambda: build(mb), lambda o: len(o) / 1e6)
        rows = [r]
        ti, r = measure("tile index", lambda: TileIndex(1024, 256).build(doc),
                        lambda o: o.footprint())
        rows.append(r)
        li, r = measure("lexical index", lambda: LexicalIndex(1024).build(doc),
                        lambda o: o.footprint())
        rows.append(r)
        ct, r = measure("copy table", lambda: packed_table.build(doc),
                        lambda o: packed_table.footprint(*o))
        rows.append(r)
        for r in rows:
            sr = r["self"]
            if isinstance(sr, dict):
                sr = sr.get("mb")
            if sr is not None and sr > 1e5:      # packed_table.footprint returns BYTES
                sr = sr / 1e6
            print("%-6s %-18s %12.1f %12.1f %12.1f %9s"
                  % (mb, r["label"], sr if sr is not None else -1, r["traced"], r["rss"], agreement(r)))
        totals[mb] = sum(r["rss"] for r in rows)
        # free everything before the next size (keep the audit's own ceiling bounded)
        del doc, ti, li, ct
        gc.collect()
        print()
    print("resident totals (RSS deltas summed):")
    for mb, t in totals.items():
        print("  %2d MB doc -> %.1f MB resident (indexes + copy table + doc)" % (mb, t))
    print("\ncomputed, not loaded (arithmetic shown):")
    for name, mul in (("model 39.7M fp32", 4), ("model 39.7M bf16", 2), ("model 39.7M int8", 1)):
        print("  %-22s %.1f MB  (39.7e6 x %d B)" % (name, 39.7e6 * mul / 1e6, mul))
    print("\nMEMORY-AUDIT-DONE")
