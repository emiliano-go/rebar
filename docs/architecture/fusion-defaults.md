# Fusion defaults

What the fused modes do is in [Decoding and serving](decoder.md); this page
records which ones are on by default and what a value can or cannot change.

- `REBAR_FUSION` (`organ/fused_decode.py`): `grammar`, `trace`. Mandatory
  core: `grammar,trace`.
- `REBAR_FUSION_ANSWER` (`organ/fused_answer.py`): `verify`, `render`,
  `trace`. Mandatory core: `verify,render,trace`. Optional arm: `compose`
  (`organ/answer_plan.py`).

The cores are always on and no setting can remove them: fusion is the default
with no way to turn it off. The variables can only add modes, and an
`off`/`0` value or a `-name` that names a core mode is a no-op.

The fused decode modes run inside the neural decoder. LongMemEval answers are
produced by the consumer over retrieved spans, so the LME harness never enters
that path (it does not load the neural stack): only the fused-answer policy
crosses into the LME answer.

## The decode modes

`grammar` is the only mode that moves the decoder, and it is already default:
the constrained-decode templates are expanded with the values the organ
already computed and verified, so a slot the context knows is not re-guessed
byte by byte. `trace` records the field verdict after the decode and cannot
change a value by construction.

## Removable fallbacks

Every arm degrades to the baseline instead of failing, which is what makes
them removable:

- fused decode -> ordinary decode when the fused context is missing or the
  mode list is unknown;
- fused answer -> the consumer's answer when the policy is off, has no
  fields, or the mode list is unknown.

The fused-answer core modes are described in [Consumer and
resolution](consumer.md): `verify` applies the type, unit and zero-support
checks, `render` renders the grounded value, and `trace` records the verdict
on the result. The optional `compose` mode adds the typed answer plan of
`organ/answer_plan.py`.
