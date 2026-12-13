"""TileIndex retrieval channel (A2): BM25+trigram RRF fusion in
ranked_spans over the real ingest path. Identifiers, dates and
version markers that the BM25 tokenizer drops must still retrieve."""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_DECODER"] = "0"

fails = 0


def check(msg, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + msg + (("  " + str(detail)) if not ok else ""))
    if not ok:
        fails += 1


import rebartools.tool_ctl as tool_ctl  # noqa: E402

root = tempfile.mkdtemp(prefix="tile_retrieval_")
folder = os.path.join(root, "docs")
os.makedirs(folder)
files = {
    "a.md": "# Delivery update\nThe desk will be delivered on 19/12/26 instead of 20/12/26.\n",
    "b.md": "# Invoice H064\nInvoice H064 total is 120 dollars for hosting.\n",
    "c.md": "# Invoice H065\nInvoice H065 total is 999 dollars for travel.\n",
    "d.md": "# Servidor\nA manutencao do servidor acontece no sabado.\n",
    "e.md": "# Changelog\nVersion v2 fixes the billing bug.\n",
    "f.md": "# Changelog old\nVersion v1 had the billing bug.\n",
}
for name, text in files.items():
    open(os.path.join(folder, name), "w", encoding="utf-8").write(text)

ctl = tool_ctl.ToolCtl(user="default", data=os.path.join(root, "data"))
r = ctl._docs_ingest(folder)
check("ingest done", r.get("status") == "done", r)
_ing, ce = ctl._docs_modules()
ctx = ctl.docs["ctx"]
L = ctl.docs["L"]
check("tile channel built at ingest", ctx.get("tiles") is not None)


def top_files(query, k=10):
    return [hdr for _tx, hdr in ce.ranked_spans(query, L, ctx, k=k)]


check("exact identifier retrieves its file first",
      top_files("H064").__getitem__(0) == "b.md", top_files("H064")[:3])
check("date retrieves its file",
      "a.md" in top_files("19/12/26 delivery")[:3],
      top_files("19/12/26 delivery")[:3])
check("version v2 outranks v1 for v2 query",
      top_files("version v2 billing")[:1] == ["e.md"],
      top_files("version v2 billing")[:3])
check("accent-free query retrieves accented-topic file",
      "d.md" in top_files("manutencao servidor"), top_files("manutencao servidor")[:4])
_kind, _val, _span = ce.answer("what is Z999", L, ctx)
check("unknown identifier abstains at answer level",
      _kind == "abstain", (_kind, _val))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
