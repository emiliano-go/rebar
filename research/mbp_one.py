"""Run one MBP cell (the machine kills long runs; each cell completes on its own)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mbp_probe import run
mode, masked = os.environ["CELL"].split("|")
rec = run(mode, masked == "masked")
out = json.load(open("mbp_probe.json")) if os.path.exists("mbp_probe.json") else {}
out[os.environ["CELL"]] = rec
json.dump(out, open("mbp_probe.json", "w"), indent=1)
print("saved %s -> %s" % (os.environ["CELL"], rec))
