# Experiments for 05-multiturn-tool-rollouts

## Goal
Determine whether Rebar's BFCL v3 overall (23.96%) is limited by single-turn training signal, and
whether multi-turn rollout training moves it.

## Design
- Arm A: SFT on single-turn tool calls (current-ish baseline).
- Arm B: SFT on complete multi-turn trajectories.
- Arm C: B + multi-turn rollout RL with outcome reward (GRPO-family).
- Arm D: C + per-turn credit (to test the secondary factor).
- Arm E: C but with reward only on final answer (to test reward informativeness).
- Metrics: BFCL v3 overall and per category (multi-turn, irrelevance, parallel, simple), trajectory completion %, grounded-final %, seeds >=3.

## Procedure
1. Log base-policy success rate per BFCL category and estimate the expected number of winning groups
   (groups where every sample fails contribute nothing).
2. Train B first; if success rate is still near zero, stop and improve SFT data before RL.
3. Run C with the BFCL checker in the loop; checkpoint every few steps and evaluate on a held-out slice.
4. Stop at first saturation (the 48/52-by-step-25 pattern); do not keep training.
5. Repeat D and E at the best checkpoint.

## Controls and leakage checks
- Hold out BFCL questions; train only on the practice stream built from BFCL tools (as 2612.28037 does).
- Check no tool simulator state is visible in the prompt beyond what a real agent sees.
- Verify grounded finals by tracing answers to tool payloads.
- Detect over-calling on BFCL irrelevance before/after (see finding 06).
- Re-run with the reward log audited: any score jump >5 points must be explained by a code/infra change, not luck (the 10-14 point masquerades).

## Cheap CPU pre-check (feasible now)
Counting winning groups needs no GPU: take logged Rebar rollouts on BFCL-style tasks and compute, per
prompt group, whether at least one sample succeeds and how many groups are expected to contain a
success. Command sketch: `python3 winning_groups.py --rollouts logs/bfcl.jsonl --group 8 --estimate-variance`.

## Expected outcome
If the pattern transfers, C beats A/B substantially on multi-turn completion and modestly on BFCL
overall; D adds little; E loses most of the gain. A flat result would mean Rebar's base success rate is
below the RL threshold and the next step is SFT data, not RL.
