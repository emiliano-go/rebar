/-! Basic definitions shared by the reasoning proofs. -/
namespace ReasoningProofs

variable {α : Type}

/-- Cost of a list of checks: the sum of their per-check costs. -/
def cost (c : α → Nat) (l : List α) : Nat := (l.map c).sum

theorem cost_nil (c : α → Nat) : cost c [] = 0 := rfl

theorem cost_cons (c : α → Nat) (v : α) (l : List α) :
    cost c (v :: l) = c v + cost c l := by
  simp [cost]

theorem cost_append (c : α → Nat) (l1 l2 : List α) :
    cost c (l1 ++ l2) = cost c l1 + cost c l2 := by
  simp [cost, List.map_append, List.sum_append]

end ReasoningProofs
