# training

Scripts that produce the arms. None of them run as part of serving.

| Script | What it does |
|---|---|
| `intent_data.py` | Generates the intent training streams from the canonical templates |
| `train_intent.py` | Trains a decoder arm (the repair loop's weights) |
| `train_slot.py` | Trains the slot tagger |
| `extract_data.py` | Pulls routing pairs out of the BFCL and SNIPS harnesses |
| `composition_data.py` | Generates the four-family compositional train/val corpus |
| `eval_composition.py` | Scores a checkpoint on that corpus with calibration bands and Wilson intervals |
| `train_schema_call_decoder.py` | Fine-tunes Pointer-Copy as a schema-conditioned call decoder |
| `train_schema_call_decoder_cq.py` | Adapts that decoder to the CQ encoder used by Rust serving |
| `export_pointer_copy_cq.py` | Exports a Pointer-Copy checkpoint to the Rust `RBCQPCG1` format |

The rest of the directory supports those six: `*_test.py` suites, probes
(`*_probe.py`, `reach_curve.py`), evaluation arms (`eval_*.py`), data builders
(`intent_build.py`, `intent_mix.py`, `skill_pairs.py`, `oov_rows.py`,
`identity_rows.py`, `latent_slots.py`) and the record and gate tools
(`ledger.py`, `run_record.py`, `stage_gate.py`, `stage_verdict.py`,
`holdout_audit.py`). `run_suites.py` discovers the suites through `training`
in `SUITE_DIRS`.

## The one coupling to respect

`organ/grammar.py` (re-exported by `tool_system/grammar.py`) does not import
`intent_data.py`; `organ/decoder.py` **parses it**, reading the `CANONICALS`
block to build the decode state machines. The grammar in production is
therefore always the grammar the generator trained on. If you rename or
restructure that block, the grammar changes with it, which is the point, but it
also means a syntax change there can break decode startup. Run
`python3 run_suites.py -k grammar` after touching it.

## Arms

Arms are checkpoint files named `rebar8_intent_<tag>.pt`. The production arm is
`rebar8_intent_v3d.pt`; the base network is `rebar8_v6_clean.pt`. Point
`REBAR_INTENT_CKPT` at the arm you want the repair loop to load. The published
copy of the production arm is `models/rebar-intent-v3d.pt` (release `v0.1.0`),
which is what `scripts/bootstrap.sh` downloads.
