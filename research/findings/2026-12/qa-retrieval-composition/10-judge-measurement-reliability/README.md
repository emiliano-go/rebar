# Judge variance can exceed the system effects Rebar is chasing

## Claim

LLM-judge scores are not a stable measurement instrument. Changing only the
judge moves a LoCoMo score by up to 7.2 points and changing only the answer
prompt by up to 9.3; a judge swap moves LME/LoCoMo accuracy 2.0-8.4 points in a
second study. Judges also follow numerical anchors rather than rubric semantics,
and they are systematically more lenient toward more capable answerers.
Agreement between judges is not accuracy. Any Rebar claim of a few points on LME
must therefore fix and report judge + prompt, calibrate agreement against a
deterministic proxy or human audit, and treat small deltas as unresolved.

## Mechanism

- **Scale-direction bias:** inverting numeric anchors while keeping the rubric text changes verdicts; raw flip agreement hides this because judges differ in self-consistency.
- **Capability/leniency bias:** strong examinees get systematically higher scores from every judge.
- **Prompt/format effects:** 7-step prompts add reasoning, remove length limits, and change what is judged - three confounds at once; longer answers are rewarded.
- **Length/verbosity:** F1-style metrics can reward a verbose wrong answer over a concise correct one.
- Mitigations: fix and report the protocol; floor-normalize reversal agreement; average both anchor directions; aggregate multiple judges with error-rate weights; audit disputed items against humans; use deterministic nuggets for dates/numbers where possible.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.19199 LoCoMo score | Same answers: 75.5 (gpt-4.1-mini judge), 73.0 (gpt-4o-mini), 68.2 (DeepSeek) = 7.2-point spread. Prompt switch: +4.6 to +9.3. Blind human check: unanimous verdicts match human 29/30; disputed-answer agreement gpt-4.1-mini 65/103, DeepSeek 57, gpt-4o-mini 47. Date-lenient judge: temporal 50.5 -> 58.3. External audit: standard LoCoMo judge accepts 63% of vague on-topic wrong answers. |
| 2611.25588 Scale-direction bias | 7 judges x 5 benchmarks: non-negative deficits in all 35 cells, strictly positive in 34, 30 above the 0.02 threshold. SummEval raw flip agreement ranks Gemma-4-31B second (.808 vs gpt-5.4 .819) but floor-normalized deficit puts it sixth (.169 vs .042). Larger models are not immune (Qwen3.5-122B worse than 27B on 4/5). Bidirectional anchor averaging reduces dependence without hurting human alignment. |
| 2609.12002 Trust judges | 36 judge-examinee pairs: judge accuracy r >= .90 with task accuracy; directional bias r <= -.83; leniency toward more capable examinees r >= .83. Label-free weighted majority voting tracks an oracle within 0.5 pp under distribution shift. |
| 2611.00491 VoirDire | Counterfactual intervention calibration of judge panels: MAE -26.8% max, +5.3 pp RewardBench 2, +5.1 pp Chatbot Arena. |
| 2612.28614 Substrate | Changing only the judge across 15 pre-specified runs shifted accuracy 2.0-8.4 pp on LME-S/LoCoMo. |
| 2611.40954 Vernier | Tri-judge protocol: DeepSeek judge cross-validated against GPT-4o-2024-11-20 and local Qwen3.5-27B at 95.6-97.4% agreement, kappa .89-.93. |
| 2608.27925 Entity graph | A verbose wrong answer gets F1 0.429 while the concise correct answer gets 0.364. |

## Recurring pattern and effect sizes

- Judge/prompt variance: 2-9 points, comparable to or larger than most LME system deltas.
- Reversal deficits: 0.008-0.333 across judges; ranking can invert after floor normalization.
- Multi-judge calibration: +5 pp accuracy on preference benchmarks; label-free weighting within 0.5 pp of oracle.

## Contradictions and limits

- Not all judges disagree: unanimous verdicts were 29/30 correct, and a tri-judge protocol reached kappa .89-.93. Protocol discipline works.
- Floor normalization needs repeated passes; most evaluations do not have them.
- Human audits are small and often by authors.

## Transfer to Rebar

**Organ/eval:** a judge-calibration harness: fixed judge + prompt recorded per run; bidirectional anchor averaging for the local judge; a deterministic EM/date/number proxy beside the LLM judge; a 100-case human spot-check on disputed items; multi-judge weighted aggregation for headline numbers.

**Expected effect:** does not directly raise LME, but prevents chasing noise and validates whether any organ's +1-3 pp is real. Rebar's local judge 31.7% is low enough that a probe-style readout (finding 08) may be a better instrument than generative scoring.

**Risks:** over-engineering evaluation; judge changes break comparability with archived numbers - keep the official protocol for benchmark comparability and use the calibrated panel only for internal decisions.
