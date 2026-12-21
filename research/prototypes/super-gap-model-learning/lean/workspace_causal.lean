-- The prefix-workspace state is causal by construction.
-- state_t = sum_{s <= t} u_s * v_s, updated incrementally in one pass.
-- We prove the incremental definition equals the "all past terms" sum.

namespace Workspace

/-- Running prefix sum of a stream, as the model computes it. -/
def prefixSum (f : Nat → Int) : Nat → Int
  | 0 => f 0
  | n + 1 => prefixSum f n + f (n + 1)

/-- The same thing written as a fold over the positions seen so far. -/
theorem prefixSum_eq_range (f : Nat → Int) :
    ∀ n, prefixSum f n = (List.range (n + 1)).foldl (fun a i => a + f i) 0
  | 0 => by
      rw [show List.range 1 = [0] from rfl]
      simp [prefixSum]
  | n + 1 => by
      have h : prefixSum f (n + 1)
          = (List.range (n + 1)).foldl (fun a i => a + f i) 0 + f (n + 1) := by
        rw [prefixSum, prefixSum_eq_range f n]
      rw [h]
      have hr : List.range (n + 2) = List.range (n + 1) ++ [n + 1] := by
        simpa using List.range_succ (n := n + 1)
      rw [hr, List.foldl_append]
      simp

/-- Causality: the state at step n+1 contains exactly the state at n plus the
new term - no future term can enter, and no past term is dropped. -/
theorem prefixSum_step (f : Nat → Int) (n : Nat) :
    prefixSum f (n + 1) = prefixSum f n + f (n + 1) := by
  rw [prefixSum]

end Workspace
