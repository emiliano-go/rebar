/-!
# Band-schedule bounds for a 3.08M byte-level decoder

Machine-checked companions to the super-decode findings:

* `passes` is the number of weight sweeps for `R` rows when one sweep covers
  `B` rows; it is the least such number (`le_passes_mul`, `passes_pred_mul_lt`).
* Band-major verification of `K+1` tokens uses one sweep; token-major uses
  `K+1`; they agree only when `K = 0`.
* For a layered band DAG (each layer = independent kernels), `layerTime` is at
  least every task in the layer and at least the layer's work over `p`
  workers; hence `makespan` bounds both the critical path and `work / p`.

Checked with Lean 4.37.1, core only (no Mathlib).
-/

/-- Weight sweeps needed to process `R` rows when one sweep covers `B` rows. -/
def passes (R B : Nat) : Nat := (R + B - 1) / B

/-- The sweep count is sufficient: `passes R B` sweeps cover all `R` rows. -/
theorem le_passes_mul {R B : Nat} (hB : 0 < B) : R ≤ passes R B * B := by
  unfold passes
  have h := Nat.div_add_mod (R + B - 1) B
  rw [Nat.mul_comm] at h
  have hmod := Nat.mod_lt (R + B - 1) hB
  omega

/-- The sweep count is minimal: one fewer sweep cannot cover all rows. -/
theorem passes_pred_mul_lt {R B : Nat} (hR : 0 < R) (hB : 0 < B) :
    (passes R B - 1) * B < R := by
  unfold passes
  have h := Nat.div_add_mod (R + B - 1) B
  rw [Nat.mul_comm] at h
  have hmod := Nat.mod_lt (R + B - 1) hB
  have hq : 0 < (R + B - 1) / B := Nat.div_pos (by omega) hB
  have hsub : ((R + B - 1) / B - 1) * B = (R + B - 1) / B * B - B := by
    rw [Nat.sub_mul, Nat.one_mul]
  omega

/-- Band-major verify of `K+1` tokens needs one weight sweep. -/
theorem band_major_one_sweep (K : Nat) : passes (K + 1) (K + 1) = 1 := by
  unfold passes
  exact Nat.div_eq_of_lt_le (k := 1) (n := K + 1) (by omega) (by omega)

/-- Token-major verify of `K+1` tokens needs `K+1` sweeps (one row each). -/
theorem token_major_sweeps (K : Nat) : passes (K + 1) 1 = K + 1 := by
  unfold passes
  omega

/-- The two schedules agree only for a single token. -/
theorem schedules_agree_iff (K : Nat) : passes (K + 1) 1 = passes (K + 1) (K + 1) ↔ K = 0 := by
  rw [band_major_one_sweep, token_major_sweeps]
  omega

/-- Largest task in a layer. -/
def layerMax : List Nat → Nat
  | [] => 0
  | d :: ds => max d (layerMax ds)

/-- Every task in a layer is at most the layer maximum. -/
theorem task_le_layerMax {d : Nat} {layer : List Nat} (hd : d ∈ layer) :
    d ≤ layerMax layer := by
  induction layer with
  | nil => simp at hd
  | cons a as ih =>
    rw [List.mem_cons] at hd
    simp only [layerMax]
    rcases hd with rfl | hd
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih hd) (Nat.le_max_right _ _)

/-- Time for one layer on `p` workers: bounded below by its largest task and
by its total work divided by `p`. -/
def layerTime (p : Nat) (layer : List Nat) : Nat :=
  max (layerMax layer) ((layer.sum + p - 1) / p)

/-- Every task in a layer finishes within the layer's time. -/
theorem task_le_layerTime {p d : Nat} {layer : List Nat} (hd : d ∈ layer) :
    d ≤ layerTime p layer :=
  Nat.le_trans (task_le_layerMax hd) (Nat.le_max_left _ _)

/-- A layer's work fits in `p` times its time (for `p > 0`). -/
theorem work_le_layerTime {p : Nat} (hp : 0 < p) (layer : List Nat) :
    layer.sum ≤ p * layerTime p layer := by
  have h1 : layer.sum ≤ passes layer.sum p * p := le_passes_mul hp
  have h2 : passes layer.sum p = (layer.sum + p - 1) / p := rfl
  rw [h2] at h1
  have h3 : (layer.sum + p - 1) / p ≤ layerTime p layer := Nat.le_max_right _ _
  have h4 : p * ((layer.sum + p - 1) / p) ≤ p * layerTime p layer :=
    Nat.mul_le_mul_left p h3
  have h5 : ((layer.sum + p - 1) / p) * p = p * ((layer.sum + p - 1) / p) :=
    Nat.mul_comm _ _
  omega

/-- Sequential layers: the makespan is the sum of the layer times. -/
def makespan (p : Nat) : List (List Nat) → Nat
  | [] => 0
  | layer :: rest => layerTime p layer + makespan p rest

/-- Total work of all layers. -/
def totalWork (layers : List (List Nat)) : Nat :=
  (layers.map List.sum).sum

/-- The critical path: one longest task per layer, summed. -/
def criticalPath (layers : List (List Nat)) : Nat :=
  (layers.map layerMax).sum

/-- The makespan is at least the critical path. -/
theorem criticalPath_le_makespan (p : Nat) (layers : List (List Nat)) :
    criticalPath layers ≤ makespan p layers := by
  induction layers with
  | nil => simp [criticalPath, makespan]
  | cons layer rest ih =>
    have h : layerMax layer ≤ layerTime p layer := Nat.le_max_left _ _
    simp only [criticalPath, makespan, List.map_cons, List.sum_cons] at ih ⊢
    omega

/-- The makespan is at least the total work divided by the worker count. -/
theorem totalWork_le_makespan {p : Nat} (hp : 0 < p) (layers : List (List Nat)) :
    totalWork layers ≤ p * makespan p layers := by
  induction layers with
  | nil => simp [totalWork, makespan]
  | cons layer rest ih =>
    have h := work_le_layerTime hp layer
    simp only [totalWork, makespan, List.map_cons, List.sum_cons]
    calc
      layer.sum + (rest.map List.sum).sum
          ≤ p * layerTime p layer + p * makespan p rest := Nat.add_le_add h ih
      _ = p * (layerTime p layer + makespan p rest) := by rw [Nat.mul_add]
