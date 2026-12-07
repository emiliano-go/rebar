"""Merge helper: continuation base for train_intent.py resume.

The v5a save lacks the 'gates' dict (train_intent.py saves only model
weights), so resuming directly from it would run with default gate state.
This merges the BASE checkpoint's gates + index with the tuned model
weights into a continuation base.
"""
import sys

import torch

base_path, tuned_path, out_path = sys.argv[1:4]
base = torch.load(base_path, map_location="cpu", weights_only=False)
tuned = torch.load(tuned_path, map_location="cpu", weights_only=False)
base["model"] = tuned["model"]
base["steps_so_far"] = tuned.get("steps", 0)
torch.save(base, out_path)
print("merged %s + %s -> %s (base gates kept, tuned weights)"
      % (base_path, tuned_path, out_path))
