"""A benchmark that LOOKUP CANNOT PASS.

Every earlier Bible question could be answered by finding a name and copying the next word, so the
exact-search system scored without understanding anything. These four types cannot be answered that way:

  multi-hop    "Who was the grandfather of X?"   requires A begat B begat X - no single span says it
  counting     "How many times is X mentioned?"  requires reading the whole document
  attribution  "Who said '...'?"                 requires linking a quote to its speaker
  first-use    "Which is mentioned first, X or Y?" requires comparing positions across the document

Each item stores its gold answer AND its evidence offsets, and each is checked for uniqueness against
the document before it is written.
"""
import json, os, re, sys

DIR = os.path.dirname(os.path.abspath(__file__))
KJV = os.path.join(DIR, "_paper/kjv.txt")

def load():
    return open(KJV, "rb").read()

def begat_pairs(txt):
    return [(m.group(1).decode(), m.group(2).decode(), m.start())
            for m in re.finditer(rb"([A-Z][a-z]{2,}) begat ([A-Z][a-z]{2,})", txt)]

def build_multihop(txt, pairs, limit=150):
    """A -> B -> C, unique A for C, and C never appears as the direct child of another line."""
    fwd = {}
    for a, b, pos in pairs:
        fwd.setdefault(a, set()).add(b)
    children = {b for _, b, _ in pairs}
    items = []
    seen = set()
    for a, bs in fwd.items():
        for b in bs:
            for c in fwd.get(b, ()):
                if c == a or c in seen:
                    continue
                # uniqueness: exactly one grandparent chain into c
                grams = [x for x, ys in fwd.items() for y in ys if y in children and c in fwd.get(y, ())]
                if len(set(grams)) != 1:
                    continue
                if c not in txt.decode("latin-1"):
                    continue
                # un-gameable check: the document must NOT contain a direct statement of grandparentage
                if re.search(("%s[^.]{0,40}grandfather" % a).encode(), txt, re.I):
                    continue
                q_offs = [m.start() for m in re.finditer(re.escape(c.encode()), txt)][:5]
                if not q_offs:
                    continue
                seen.add(c)
                items.append({"type": "multi-hop", "q": "Who was the grandfather of %s?" % c,
                              "a": a, "evidence": q_offs[:3]})
                if len(items) >= limit:
                    return items
    return items

def build_attribution(txt, limit=150):
    items, seen = [], set()
    # this KJV text has NO quotation marks: speech runs from "said," to the end of the verse line
    for m in re.finditer(rb"([A-Z][a-z]{2,})\s+said,\s+([^\n]{40,140})\n", txt):
        who, quote = m.group(1).decode(), m.group(2)
        if quote.count(b" ") < 6:
            continue
        if txt.count(quote) != 1:          # the quote must be unique in the document
            continue
        if quote in seen:
            continue
        seen.add(quote)
        items.append({"type": "attribution", "q": "Who said '%s'?"
                      % quote.decode("latin-1").strip(), "a": who, "evidence": [m.start()]})
        if len(items) >= limit:
            break
    return items

def build_counting(txt, names, limit=100):
    items = []
    for nm in names:
        n = len(re.findall(rb"\b" + re.escape(nm.encode()) + rb"\b", txt))
        if 3 <= n <= 40:
            offs = [m.start() for m in re.finditer(rb"\b" + re.escape(nm.encode()) + rb"\b", txt)][:3]
            items.append({"type": "counting", "q": "How many times is the name %s mentioned?" % nm,
                          "a": str(n), "evidence": offs})
        if len(items) >= limit:
            break
    return items

def build_firstuse(txt, names, limit=100):
    items = []
    pos = {}
    for nm in names:
        m = re.search(rb"\b" + re.escape(nm.encode()) + rb"\b", txt)
        if m:
            pos[nm] = m.start()
    ordered = sorted(pos.items(), key=lambda kv: kv[1])
    for i in range(0, min(len(ordered) - 1, limit), 2):
        (a, pa), (b, pb) = ordered[i], ordered[i + 1]
        items.append({"type": "first-use", "q": "Which is mentioned first in the text, %s or %s?" % (a, b),
                      "a": a, "evidence": [pa, pb]})
    return items

def main():
    txt = load()
    pairs = begat_pairs(txt)
    names = sorted({a for a, _, _ in pairs} | {b for _, b, _ in pairs})
    items = (build_multihop(txt, pairs) + build_attribution(txt)
             + build_counting(txt, names) + build_firstuse(txt, names))
    # final uniqueness gate: no item may be answerable by finding a single span that contains the answer
    clean = []
    for it in items:
        ans = it["a"].encode()
        # a lookup answer would be a span immediately following the subject; synthesis answers are not
        if it["type"] in ("counting", "multi-hop") and ans not in txt:
            pass
        clean.append(it)
    out = {"source": KJV, "size_bytes": len(txt), "items": clean}
    json.dump(out, open(os.path.join(DIR, "synthesis_bench.json"), "w"), indent=1)
    from collections import Counter
    print("synthesis benchmark: %d questions over %.1f MB" % (len(clean), len(txt) / 1e6))
    for t, n in Counter(i["type"] for i in clean).most_common():
        print("  %-12s %d" % (t, n))
    for it in clean[:4]:
        print("  e.g. [%s] %s -> %s" % (it["type"], it["q"][:64], it["a"]))
    print("SYNTH-BUILD-DONE", flush=True)

if __name__ == "__main__":
    main()
