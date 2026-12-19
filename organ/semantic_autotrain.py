"""Gated background auto-retrain for the learned semantic routing head.

When a new tool is registered (or a tool's spec changes), the linear head in
``organ/semantic_head.npz`` no longer covers it: the runtime fails closed on a
class/registry mismatch and would simply abstain for the new tool. This module
turns that gate into an automatic, bounded, reversible maintenance job:

  update_status(tools, artifact_path) -> up_to_date | needs_retrain | error
  synthesize_spec_examples(tool_spec) -> deterministic train/eval rows from the
      tool's own registry spec (phrasing templates, nouns, keywords,
      description, actions) plus a fixed off-topic negative list
  retrain(tools, artifact_path, out_dir, gate_config=...) -> trains only the
      small linear head on the frozen decoder's cached hidden features + live
      features for the new examples, calibrates thresholds on train-only
      grouped CV, runs validation gates, and swaps the artifact atomically
      with os.replace ONLY when every gate passes (with a rollback copy)
  schedule_update(...) -> non-blocking background thread guarded by a lockfile
  rollback(artifact_path, backup_path) -> atomic restore of a previous artifact

Design notes:

- Old examples reuse the cached route features
  (research/jepa/pilot/features_v3.npz, keyed by an ordered text hash); only
  the new synthetic texts are embedded live. The decoder is never retrained.
- Synthetic examples are built ONLY for tools/actions the artifact does not
  cover; existing classes keep their real training rows (train.jsonl + the
  polarity hard negatives + augmentation as in research/jepa/pilot/train_head.py).
- Gates use the frozen validation split research/jepa/data/val.jsonl (accuracy
  not below the old artifact's, false-route <= 0.05, abstention on positives
  <= 0.30) plus a held-out-template split of the synthetic new-tool examples
  (top-1 and recall@3 floors). Any failure keeps the previous artifact
  byte-identical.
- The artifact is written in the same meta v3 schema the runtime
  (organ/semantic_route.py) loads, including the checkpoint sha256 binding,
  class digest and registry digest.
- The head fit is backend-selectable (``train_backend``): core-rs
  ``rb_train_head`` (Rust; the default when the library is built), a NumPy
  port, or the historical torch path on CPU/CUDA. Live feature extraction can
  run on CPU or CUDA (``feature_device``). An unavailable choice falls back to
  the CPU path instead of failing the retrain, and the backend that actually
  ran is recorded in the report and artifact meta.
- Everything in the request path is untouched: this module only writes after
  the caller asks it to, and schedule_update runs off-thread.
- Untrusted tool specs are treated as data: only fixed templates, sampled
  values and simple text validation are used, the synthetic example count is
  bounded per action and the whole spec is part of the registry digest.

CLI (from the repo root)::

    python -m organ.semantic_autotrain status --artifact organ/semantic_head.npz
    python -m organ.semantic_autotrain retrain --artifact PATH --out-dir DIR
    python -m organ.semantic_autotrain schedule --artifact PATH --out-dir DIR
    python -m organ.semantic_autotrain rollback --artifact PATH --backup PATH
"""
import os as _os
import sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO not in _sys.path:  # script mode: python organ/semantic_autotrain.py
    _sys.path.insert(0, _REPO)
from organ.semantic_spec import *  # noqa: F401,F403
from organ.semantic_spec import (_REPO, _PILOT, _DATA, _registry_path, _OFF_TOPIC, _NEGATION_NEGATIVES, _ACTION_PATTERNS, _FIELD_POOLS, _SLOT_ALIASES, _STOPWORDS, _repo_path, _sha256_text, _sha256_file, _as_tool_map, _MCP_ACTION_WORDS, _MCP_FIELD_TYPES, _missing_torch, _tool_fingerprint, _load_artifact_meta, _covered, _coverage, _normalize, _sample_value, _fill_template, _template_action, _KW_WRAPPERS, _KW_SYN_VERBS, _KW_STRUCTURAL, _KW_ORDERS, _KW_IMPERATIVE, _kw_typo, _kw_transform)  # noqa: F401
from organ.semantic_head import *  # noqa: F401,F403
from organ.semantic_head import (_atomic_write_json, _status_path, _write_status, _import_pilot, _load_old_features, _feature_device, _embed_texts, _train_backend, _family_index, _metrics_for, _head_from_artifact, _write_artifact, _train_head_frozen, _fit_head, _select_policy, _val_gate_reasons)  # noqa: F401
from organ.semantic_retrain import *  # noqa: F401,F403
from organ.semantic_retrain import (_notify_runtime_reload)  # noqa: F401
from organ.semantic_runtime import *  # noqa: F401,F403
from organ.semantic_runtime import (_hook_paths, _JOBS, _JOBS_LOCK, _pid_alive, _lock_owner_pid, _lock_running, _acquire_lock, _parse_gate)  # noqa: F401



if __name__ == "__main__":
    raise SystemExit(main())
