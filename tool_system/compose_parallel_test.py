"""Parallel merge drafting in organ/compose.py, and the research scan.

The merge prompts are independent, so compose_sections drafts them on a
small pool. These gates hold the contract: the parallel document is
byte-identical to the sequential one, section order survives, one failing
draft degrades exactly as it did in the sequential loop, and the research
local-material scan still selects the same sentences as a plain walk of
the documents tree (the Rust organ archive offers ranked retrieval by
doc_id, not that exhaustive file selection, so the scan is unchanged).
"""
import hashlib
import os
import random
import re
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

from organ import compose  # noqa: E402

fails = 0


def check(msg, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + msg
          + (("  " + str(detail)[:300]) if not ok else ""))
    if not ok:
        fails += 1


CASES = [
    [("Alpha", ["Alpha began in 2010 with three staff. "
                "It grew steadily through the decade."]),
     ("Beta", ["Beta expanded into Europe in 2015. "
               "Its network now spans nine countries."]),
     ("Gamma", ["Gamma opened its first lab in 2019. "
                "The lab studies coastal sensors."])],
    [("Tide clocks", ["A tide clock tracks the lunar day of 24 hours and "
                      "50 minutes. The dial turns once per lunar day."]),
     ("Spring tides", ["Spring tides arrive when the sun and moon align. "
                       "Their range is the largest in the month."]),
     ("Neap tides", ["Neap tides arrive at right angles. "
                     "Their range is the smallest in the month."])],
    [("One", ["The first section has a single long sentence that should "
              "survive verbatim in the assembled document."]),
     ("Two", ["The second section adds detail. It also has a second "
              "sentence for the conclusion lift to consider."]),
     ("Three", ["The third section closes the document. Nothing here "
                "depends on the order the drafts finish in."])],
]


def _seed_of(prompt, seed):
    h = hashlib.sha256(("%d:%s" % (seed, prompt)).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def grounded_gen(seed):
    """Pure per-prompt generator: same prompt, same text, any call order."""
    def gen(prompt):
        a = prompt.split("Passage A: ", 1)[1].split("\nPassage B:", 1)[0]
        b = prompt.split("Passage B: ", 1)[1].split("\nTransition:", 1)[0]
        r = random.Random(_seed_of(prompt, seed))
        lead = r.choice(["and then ", "meanwhile ", "in the same way "])
        extra = r.choice([s.strip() for s in re.split(r"(?<=[.!?])\s+", a)
                          if s.strip()])
        return lead + b.strip() + " " + extra
    return gen


def run(sections, gen, workers):
    old = getattr(compose, "_MERGE_WORKERS", 1)
    compose._MERGE_WORKERS = workers
    try:
        return compose.compose_sections(sections, generate=gen)
    finally:
        compose._MERGE_WORKERS = old


# 1. byte-identical output, three seeded cases
for i, sections in enumerate(CASES):
    gen = grounded_gen(i)
    seq = run(sections, gen, 1)
    par = run(sections, gen, 4)
    check("case%d sequential and parallel are byte-identical" % i,
          bool(seq) and seq == par,
          (repr(seq)[:120], repr(par)[:120]))

# 2. section order preserved
sections = CASES[0]
par = run(sections, grounded_gen(7), 4)
heads = [h for h, _ in sections]
pos = [par.find(h) for h in heads]
check("section headings appear in input order", -1 not in pos
      and pos == sorted(pos), (heads, pos))
check("each merge sits between its two sections",
      par.find("and then Beta") > pos[0] and par.find("and then Beta") < pos[1],
      par[:400])

# 3. one failing section: same degradation as the sequential loop
def failing_gen(prompt):
    if "Passage B: Beta" in prompt:
        raise RuntimeError("model down")
    return grounded_gen(3)(prompt)


seq_fail = run(sections, failing_gen, 1)
par_fail = run(sections, failing_gen, 4)
check("failing section degrades identically in both modes",
      seq_fail == par_fail, (repr(seq_fail)[:160], repr(par_fail)[:160]))
check("other sections survive a failing section",
      "Alpha" in par_fail and "Beta" in par_fail, par_fail[:200])

# 4. the pool really overlaps drafts (fails when drafts run one by one)
state = {"active": 0, "max": 0}
lock = threading.Lock()


def busy_gen(prompt):
    with lock:
        state["active"] += 1
        state["max"] = max(state["max"], state["active"])
    try:
        time.sleep(0.1)
        b = prompt.split("Passage B: ", 1)[1].split("\nTransition:", 1)[0]
        return "and then " + b.strip()
    finally:
        with lock:
            state["active"] -= 1


run(sections, busy_gen, 4)
check("merge drafts overlap on the pool", state["max"] >= 2, state)

# 5. the research local-material scan selects the same sentences as a walk
import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="compose_parallel_",
                       dir=os.environ.get("TMPDIR") or "/var/tmp")
DATA = os.path.join(ROOT, "data")
DOCS = os.path.join(DATA, "users", "probe", "documents")
os.makedirs(os.path.join(DOCS, "nested"), exist_ok=True)
FILES = {
    "tide.md": "The tide clock follows the lunar day of 24 hours and 50 "
               "minutes. High water is shown at the top of the dial.",
    "notes.txt": "Spring tides have the largest range of the month. "
                 "The moon and sun pull in line.",
    os.path.join("nested", "more.md"): "Neap tides arrive at right angles "
                                      "and the two pulls partly cancel.",
    "ignored.bin": "tide clock binary payload",
}
for name, body in FILES.items():
    with open(os.path.join(DOCS, name), "w", encoding="utf-8") as fh:
        fh.write(body)

TOPIC = "tide clock lunar day spring neap"


def reference_walk(topic):
    """The pre-existing selection, written out independently of the tool."""
    want = {w for w in re.findall(r"[a-z][a-z'-]{3,}", topic.lower())}
    picked = []
    for docs_dir in (DOCS, os.path.join(DATA, "docs")):
        if not os.path.isdir(docs_dir):
            continue
        for root, _dirs, files in os.walk(docs_dir):
            for fn in sorted(files):
                if not fn.lower().endswith((".md", ".txt")):
                    continue
                try:
                    body = open(os.path.join(root, fn), encoding="utf-8",
                                errors="replace").read()
                except OSError:
                    continue
                for s in [s.strip() for s in
                          re.split(r"(?<=[.!?])\s+", body) if s.strip()]:
                    if len(s.split()) < 8:
                        continue
                    hit = len(want & {w.lower() for w in
                                      re.findall(r"[a-z][a-z'-]+", s.lower())})
                    if hit:
                        picked.append((s, fn))
    seen, uniq = set(), []
    for item in picked:
        if item[0] in seen:
            continue
        seen.add(item[0])
        uniq.append(item)
    uniq.sort(key=lambda item: -len(
        want & {w.lower() for w in re.findall(r"[a-z][a-z'-]+",
                                             item[0].lower())}))
    return uniq


ctl = tool_ctl.ToolCtl(user="probe", data=DATA)
got = ctl._local_material(TOPIC, None)
got_pairs = [(c["text"], c["url"]) for c in got]
want_pairs = reference_walk(TOPIC)
check("research scan returns the same sentences as the walk",
      got_pairs == want_pairs, (got_pairs, want_pairs))
check("research scan cites the files it read",
      {u for _, u in got_pairs} == {"tide.md", "notes.txt", "more.md"},
      sorted({u for _, u in got_pairs}))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
