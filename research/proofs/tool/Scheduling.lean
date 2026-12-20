/-
  Scheduling.lean

  Machine-checked core of the parallel-plan scheduling claims in WCCP
  (finding 01): dependency levels, the longest-chain span lower bound, the
  trivial one-batch case when there are no dependencies, the span <= calls
  upper bound for any batch partition, and the per-expansion cost of
  dependency reachability used for argument-binding complexity.

  No mathlib, no `sorry`. Lean 4.37.1.
-/
import Std

namespace WCCP

/-- A level assignment respects every dependency edge. -/
def LevelOk (deps : List (Nat × Nat)) (lvl : Nat → Nat) : Prop :=
  ∀ a b, (a, b) ∈ deps → lvl a < lvl b

/-- A chain of k strict increases forces the last level to be at least
    `lvl 0 + k`. -/
theorem chain_span_lower (lvl : Nat → Nat) (k : Nat)
    (h : ∀ i < k, lvl i < lvl (i + 1)) : lvl k ≥ lvl 0 + k := by
  induction k with
  | zero => simp
  | succ k ih =>
      have hk : ∀ i < k, lvl i < lvl (i + 1) := fun i hi => h i (by omega)
      have h1 := ih hk
      have h2 := h k (by omega)
      omega

/-- If the deps contain the chain 0 -> 1 -> ... -> k, every valid level
    assignment has level k at least k (normalised so level 0 is 0). -/
theorem chain_deps_span (deps : List (Nat × Nat)) (lvl : Nat → Nat) (k : Nat)
    (hchain : ∀ i < k, (i, i + 1) ∈ deps) (hok : LevelOk deps lvl) (h0 : lvl 0 = 0) :
    lvl k ≥ k := by
  have h := chain_span_lower lvl k (fun i hi => hok i (i + 1) (hchain i hi))
  omega

/-- With no dependencies a single batch is valid: every call is level 0. -/
theorem parallel_single_batch : LevelOk [] (fun _ => 0) := by
  intro a b h
  simp at h

/-- Number of nonempty batches in a partition given as batch sizes. -/
def batchCount (sizes : List Nat) : Nat :=
  (sizes.filter fun s => s > 0).length

theorem length_le_sum_of_one_le (l : List Nat) (h : ∀ x ∈ l, 1 ≤ x) : l.length ≤ l.sum := by
  induction l with
  | nil => simp
  | cons x xs ih =>
      simp only [List.length_cons, List.sum_cons]
      have hx : 1 ≤ x := h x (by simp)
      have hxs : ∀ y ∈ xs, 1 ≤ y := fun y hy => h y (by simp [hy])
      have := ih hxs
      omega

theorem sum_filter_le (p : Nat → Bool) (l : List Nat) : (l.filter p).sum ≤ l.sum := by
  induction l with
  | nil => simp
  | cons x xs ih =>
      simp only [List.filter_cons, List.sum_cons]
      split
      · simp only [List.sum_cons]
        omega
      · omega

/-- Span upper bound: a partition of n calls has at most n nonempty batches. -/
theorem batchCount_le_sum (sizes : List Nat) : batchCount sizes ≤ sizes.sum := by
  unfold batchCount
  have h1 : (List.filter (fun s => s > 0) sizes).length ≤ (List.filter (fun s => s > 0) sizes).sum :=
    length_le_sum_of_one_le _ (by
      intro x hx
      simp at hx
      omega)
  have h2 := sum_filter_le (fun s => s > 0) sizes
  omega

/-- Outgoing edges of one node: one scan of the edge list. -/
def successors (deps : List (Nat × Nat)) (u : Nat) : List Nat :=
  (deps.filter fun p => p.1 == u).map Prod.snd

/-- Expanding one node costs at most the size of the edge list: this is the
    per-node factor of argument-binding complexity (O(n * e) with a flat edge
    list, O(n + e) with an adjacency index). -/
theorem successors_length_le (deps : List (Nat × Nat)) (u : Nat) :
    (successors deps u).length ≤ deps.length := by
  unfold successors
  rw [List.length_map]
  exact List.length_filter_le ..

end WCCP
