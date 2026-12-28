"""Quote guarantee check: every quoted sentence in a reply must be a verbatim slice of a passage.

  check_quotes.py N
For the first N questions: one web_find run, then the find lane's quoting head on those passages. A quoted sentence is what the reply shows inside quotes or after "> ", with
markdown escapes removed. It passes when it is a substring of some passage.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import json  # noqa: E402
from organ import web_find, web_research as wr  # noqa: E402


def unescape(text):
    text = re.sub(r"\\(.)", r"\1", text)
    return text.replace("&amp;", "&").replace("&#91;", "[").replace("&#93;", "]")


def quoted(value):
    out = re.findall(r"“([^”]+)”", value)
    out += [l[2:] for l in value.splitlines() if l.startswith("> ")]
    # the presenter appends a citation tag after each quote: " [2]" is not quoted text
    out = [re.sub(r"\s*\[\d+\]\s*$", "", unescape(q)).strip() for q in out]
    return [q for q in out if q]


def main():
    n = int(sys.argv[1])
    qs = [json.loads(l) for l in open(os.path.join(HERE, "questions.jsonl"))][:n]
    stats = {"find": [0, 0]}
    for r in qs:
        found = web_find.find(r["q"])
        texts = [p.text for p in found.passages]
        for name in ("find",):
            res = wr.run_find_research(r["q"], user="chk-" + name, found=found)
            if res["status"] != "done":
                continue
            for q in quoted(res["value"]):
                stats[name][1] += 1
                ok = any(q in t or " ".join(q.split()) in " ".join(t.split()) for t in texts)
                stats[name][0] += ok
                if not ok:
                    print("NOT VERBATIM", name, r["id"], repr(q[:120]), flush=True)
    for name, (ok, tot) in stats.items():
        print(name, "verbatim %d of %d quoted sentences" % (ok, tot))


if __name__ == "__main__":
    main()
