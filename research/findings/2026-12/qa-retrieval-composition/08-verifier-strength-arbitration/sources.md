# Sources

1. **2611.38395** - Verification Beats Voting, If the Verifier Is Stronger: Gold-Free Answer Selection Without Re-Solving. 28 Nov 2026. https://arxiv.org/abs/2611.38395
   - Abstract/Table 1: ESV +5.0/+5.9/+3.5 with gpt-oss-120b; self-check -3.3/-2.3/-2.2; judge-select 94.1/66.0/36.7 vs ESV 93.5/62.3/27.5.
   - Section 6: "The accuracy comes from putting a stronger checker in front of the solver's own candidates; ESV's structured form contributes nothing to it"; gate overhead 43.6% vs 168%.
2. **2608.03506** - When Many Answers Are Valid, Voting Fails: Symbolic Verification for Best-of-K Causal Reasoning in LLMs. 4 Aug 2026. https://arxiv.org/abs/2608.03506
   - Abstract: CALVER 42.1% where plurality, reward model, LLM judge and confidence remain near 30%; "Scaling the judge to 72B does not close the gap"; "11 of 21 graph-valid CALVER selections differ from the benchmark's listed answer while still satisfying the requested predicate".
3. **2610.07570** - Unanimously Wrong: Certified Abstention from How Medical LLM Consensus Forms. 6 Oct 2026. https://arxiv.org/abs/2610.07570
   - Abstract: 13.4% of unanimous votes wrong on MedQA; 0.696 AUROC; 9.0% selective risk at six in ten coverage.
4. **2610.08814** - Route-Verify-Vote. 23 Sep 2026. https://arxiv.org/abs/2610.08814
   - Abstract: 74.6% -> 77.3% -> 79.4%.
5. **2608.30005** - Small Language Models as Judges for Rubric-Based Reinforcement Learning. 30 Aug 2026. https://arxiv.org/abs/2608.30005
   - Section 4.2: probe 0.835 vs generative 0.443 / logprob 0.449 macro-F1; Table 5: 0.643 vs 0.594; Table 8: 10.7x judge time.
6. **2611.00491** - VoirDire. 31 Oct 2026. https://arxiv.org/abs/2611.00491
   - Abstract: "reduces MAE by up to 26.8% ... improves accuracy by up to 5.3 percentage points".
