"""Turn messy text into a command, using the weights you downloaded.

    .venv/bin/python scripts/demo.py
    .venv/bin/python scripts/demo.py "add mlik to my shopping list"

Both halves are shown. The decoder proposes a canonical command for text the
rules cannot parse, and ToolCtl replays that proposal through the
deterministic pipeline, which is what makes a bad proposal harmless: a
proposal that invents a word or a number leaves the refusal standing.

The third example is the one worth watching. The decoder is asked to read
"add 25 to my shopping list", there is no item in it, so it invents one, and
the copy gate throws the proposal away.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

ARM = os.environ.get("REBAR_INTENT_CKPT",
                     os.path.join(ROOT, "models", "rebar-intent-v3d.pt"))
os.environ.setdefault("REBAR_DECODER", "1")
os.environ.setdefault("REBAR_TOTEM", "0")

EXAMPLES = [
    "whats on my shoping list",          # two typos, repaired
    "add mlik to my shopping list",      # one typo, repaired, executed
    "add 25 to my shopping list",        # no item in it: the model invents one
]


def head(title):
    print()
    print(title)
    print("-" * len(title))


def main(argv):
    texts = [" ".join(argv[1:])] if len(argv) > 1 else EXAMPLES
    texts = [t for t in texts if t.strip()]

    if not os.path.exists(ARM):
        raise SystemExit(
            "no arm at %s\nrun scripts/bootstrap.sh, or set REBAR_INTENT_CKPT"
            % ARM)

    from loader import describe

    meta = describe(ARM)
    head("the file")
    print("  path        %s" % os.path.relpath(meta["path"], ROOT))
    print("  size        %.1f MB" % (meta["bytes"] / 1e6))
    print("  parameters  {:,}".format(meta["parameters"]))
    print("  arch        %s" % json.dumps(meta["arch"]))

    import intent_decoder

    head("what the decoder proposes")
    proposals = {}
    for text in texts:
        proposals[text] = intent_decoder.decode(text)
        print("  in   %r" % text)
        print("  out  %r" % (proposals[text],))

    head("what the pipeline does with it")
    from rebartools import tool_ctl

    ctl = tool_ctl.ToolCtl(user="demo", data=tempfile.mkdtemp(prefix="rebar_demo_"))
    ctl.handle("add milk to my shopping list")     # something to query
    for text in texts:
        result = ctl.handle(text)
        status = result.get("status", "?")
        line = "  %-9s %r" % (status, text)
        if status != "abstain":
            bits = [result.get(k) for k in ("tool", "action") if result.get(k)]
            if bits:
                line += "   " + " ".join(str(b) for b in bits)
        else:
            line += "   refusal stands"
        print(line)
    print()
    print("  The proposal is never obeyed because a model produced it. It is")
    print("  replayed through the same validators, confirm gates and journal")
    print("  as anything typed by hand, and a proposal that invents a word")
    print("  leaves the original refusal standing.")
    print()


if __name__ == "__main__":
    main(sys.argv)
