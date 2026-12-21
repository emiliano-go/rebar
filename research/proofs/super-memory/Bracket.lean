/-
Bracketed aggregation: with several event-extraction specifications, the
answer interval is [count(intersection), count(union)].
These lemmas check the ordering and the monotonicity that the probe relies on:
  intersection ⊆ every specification ⊆ union,
and adding a specification can only widen the bracket.
-/

namespace Bracket

def inter (a b : List Nat) : List Nat := a.filter (fun x => b.elem x)

theorem mem_inter {x : Nat} {a b : List Nat} (h : x ∈ inter a b) : x ∈ a ∧ x ∈ b := by
  simp [inter] at h
  exact h

theorem inter_length_le (a b : List Nat) : (inter a b).length ≤ a.length := by
  unfold inter
  exact List.length_filter_le _ _

theorem inter_length_le_union (a b : List Nat) : (inter a b).length ≤ (a ++ b).length := by
  have h1 := inter_length_le a b
  have h2 : a.length ≤ (a ++ b).length := by simp
  omega

/-- Adding a specification cannot raise the lower end. -/
theorem lower_monotone (a b c : List Nat) :
    (inter (inter a b) c).length ≤ (inter a b).length :=
  inter_length_le _ _

/-- Adding a specification cannot lower the upper end. -/
theorem upper_monotone (a b c : List Nat) :
    (a ++ b).length ≤ (a ++ (b ++ c)).length := by simp

/-- The bracket contains every value between its ends. -/
def inBracket (lo hi g : Nat) : Bool := lo ≤ g && g ≤ hi

theorem inBracket_sound {lo hi g : Nat} (h1 : lo ≤ g) (h2 : g ≤ hi) :
    inBracket lo hi g = true := by
  simp [inBracket, h1, h2]

example : inBracket 1 12 7 = true := by native_decide
example : inBracket 1 12 38 = false := by native_decide

end Bracket
