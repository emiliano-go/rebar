import os, sys, json, collections
sys.path.insert(0, os.getcwd())
import ingest, consumer_extract

DOCS = "/home/eclipse/Documents/GitHub/trustsight/trustsight/docs"
files = []
for root, dirs, fs in os.walk(DOCS):
    dirs[:] = [x for x in dirs if not x.startswith(".")]
    for f in fs:
        files.append(os.path.join(root, f))
doc, L, ctx = ingest.ingest_files(sorted(files))
print("files: %d, corpus: %.1f KB" % (len(files), len(doc)/1e3))
for q in ["What is rule R104", "What is R110", "what is H059", "what is R022",
          "what is Z999"]:
    try:
        r = consumer_extract.answer(q, L, ctx)
    except Exception as e:
        print("Q: %s\nA: EXCEPTION %s: %s\n" % (q, type(e).__name__, e)); continue
    st, val, sp = r
    src = sp[1] if sp else None
    print("Q: %s\nA: %s\n   src=%s\n" % (q, str(val)[:400].replace("\n", " | "), src))
