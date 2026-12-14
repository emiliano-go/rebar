# Training

Training is the slow half of the Songe loop: journaled encounters become
verified pairs, verified pairs fine-tune the arms, and arms are scored by
the same gates that guard serving. Nothing trains on raw user text.

## From journal to pairs

Capture (`REBAR_CAPTURE`) journals every decoder encounter. Export turns
rows into training pairs only after verification: every pair is run
through the model and the doorman before emission, and the doorman is the
arbiter of what counts as a canonical command. The trainer
(`training/train_intent.py`) consumes pairs from `training/intent_data.py`
and cross-tool specs derived from the registry, mirroring the bench
runners exactly, so a registry template change regenerates its own
training data.

## Reach settings

Three settings size what a training step sees, and all three are recorded
in the run ledger at launch (a run enters the ledger when it starts, not
only when it ends):

- **Window**: bytes of exact attention reach. The served model is trained
  at 128; wider windows are experiments, reported with their reach column
  so a shorter reach cannot read as the claim.
- **Carry**: recurrent keys carried across tiles (the slow path). Carried
  summaries can replace the evicted middle at a compression rate; the
  rate is a parameter because a fixed one cannot be trained.
- **Tile and chunk**: tiles batch the forward pass; the chunk size is the
  memory knob (a 32,768-byte step was measured at about 2.02 GB with the
  chunk at its tile floor), and gradient checkpointing trades recompute
  for memory on the joint path.

Checkpoint discipline is enforced at launch: `--save-every` is mandatory
and must satisfy `0 < N < --steps`, so every run that is measured in hours
writes step-numbered checkpoints while it runs, and an interruption leaves
the last one behind. Checkpoints record the geometry they were trained at,
and the scorer reads that geometry back instead of assuming it.

## Loss discipline

- Document pairs are scored on the answer only, and every sample counts
  once however much of it is scored (per-sample means), so a long
  document cannot be outvoted by short pairs or vice versa.
- The pointer head trains under an auxiliary copy loss with its own
  learning-rate group (1e-3, cosine), because at the trunk rate its
  gradient is two orders smaller and the head barely moves.
- Reconstruction (summary) terms are detached before printing, and a
  reconstruction weight with nothing to reconstruct is refused at launch.
- Determinism is a feature: fixed seeds, argmax decoding, and a run record
  carrying the weights digest, peak memory, and seconds, so any two runs
  can be paired row for row instead of compared by headline rates.

## CPU and GPU paths

Both paths train the same model; they differ in which levers exist. The
CPU path is fp32 with length bucketing as the one big lever. The GPU path
adds batching, bf16 autocast with compile, and TF32 where the hardware
supports it. The full comparison, with measured step times, is in
[The model](model.md#training-speed-the-cpu-path-and-the-gpu-path).
