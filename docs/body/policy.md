<!-- description: How a head, organ, or organelle earns a place in REBAR: measure the failure class and the full body, keep the evaluator fixed, and reject per-question rules. -->

# Component evaluation

The body is the unit of measurement. A new head, organ, or organelle earns its
place by fixing a **named failure class** through the production path, without
making the rest of the body worse.

## The bar

1. **Name the failure class.** Count it, give representative examples, and say
   how many requests it affects. "Wrong place answer" is a class; "question 42
   is wrong" is a bug.
2. **Choose the layer.** A head for learned judgment, an organ for a whole job
   with its own state and evidence, an organelle for one mechanism inside an
   existing organ.
3. **Build the general mechanism.** No per-question rules, no gold lookups, no
   benchmark names. A mechanism reads like a contract: input, output, and the
   invariant it enforces.
4. **Test the pattern.** A class that fails systematically gets a deterministic
   test that fails without the component and passes with it.
5. **Measure the ebb and flow.** Run the baseline and the component on the same
   inputs, host, and flags. Report the target metric, the full-body metric,
   wins, and losses.
6. **Apply the bar.** A component ships when the gain is real, general, and
   non-regressive. A narrow patch that moves one named case is a bug fix, not a
   new organelle.
7. **Integrate.** Put the component behind its documented switch, update the
   surrounding docs, and measure it again through the production path.

## Rules

- **Do not move the scorer.** Normalizing a metric, widening a tolerance, or
  taking the best of two runs changes the ruler, not the model. The official
  metric stays the floor.
- **Do not count a probe as a conclusion.** A small slice is a probe; report the
  full slice before claiming a win.
- **Do not hide losses in a net number.** Report gains and losses separately.
- **Do not call an ablation the product.** A single-head or single-organ run is
  an experiment; the product is the active heads and organs together.
- **Do not ship a head and call it active without its checkpoint and gate.** Say
  what is loaded, what switch enables it, and which organ adopts its proposal.
- **Do not claim a ceiling.** The 150M encoder is one head, not the whole body.

## What the full body means

The full model is the active heads plus the current implementation of every
organ, run through the production runtime and the same gates. A component is not
finished until the full body shows the effect. A zero or negative change is a
result; it is not a reason to lower the bar.
