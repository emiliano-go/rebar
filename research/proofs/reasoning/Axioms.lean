import ReasoningProofs

/-! Axiom audit: every headline theorem must depend only on the standard kernel
axioms. Run with `lake env lean Axioms.lean` from the project root. -/

#print axioms ReasoningProofs.stop_bound
#print axioms ReasoningProofs.stop_lagrangian
#print axioms ReasoningProofs.lp_bias
#print axioms ReasoningProofs.lp_bias_strict
#print axioms ReasoningProofs.lp_overestimates
#print axioms ReasoningProofs.gate_iff
#print axioms ReasoningProofs.runW_spec
#print axioms ReasoningProofs.run_sound
