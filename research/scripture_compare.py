"""Does the bm25 scorer hold the scripture retrieval level? retrieve_tiles end-to-end, 150 questions."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc

doc, _ = build_doc(32)
from rebar_system import RebarSystem
S = RebarSystem(doc)
pairs = json.load(open("spike_weights/qa_expanded.json"))["test"][:150]
TILE = 1024

def recall_at(label):
    h1 = h5 = tot = 0
    for it in pairs:
        g = doc.find(it["passage"].encode()[:80]) // TILE
        if g < 0:
            continue
        spans = S.retrieve_tiles(it["q"], k=5)
        tiles = [sp.start // TILE for sp in spans]
        h1 += int(tiles and tiles[0] == g); h5 += int(g in tiles); tot += 1
    print("%-28s recall@1 %2d/%d=%.0f%%   recall@5 %2d/%d=%.0f%%"
          % (label, h1, tot, 100*h1/tot, h5, tot, 100*h5/tot), flush=True)

recall_at("tfidf (current default)")
S.lex.method = "bm25"
recall_at("bm25")
S.lex.expand = True
recall_at("bm25 + generic expand")
print("SCRIPTURE-COMPARE-DONE")
