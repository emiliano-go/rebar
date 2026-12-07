"""Run a single cot_probe config and merge it into cot_probe.json (the machine keeps
killing long multi-config background runs, so each config runs to completion on its own)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cot_probe import run
cfg, passes = os.environ["CFG"].split("@")
out = json.load(open("cot_probe.json")) if os.path.exists("cot_probe.json") else {}
out[os.environ["CFG"]] = run(cfg, int(passes))
json.dump(out, open("cot_probe.json", "w"), indent=1)
print("saved %s" % os.environ["CFG"])
