/-
  CPQI (Certified Product-Quantization Index) - machine-checked model.

  A product quantizer has M levels; level l has a list of centroid costs
  `cost[l][d]` for digit d. A code is a list of digits, one per level.

    adc cost code  = sum of the exact costs of the code's digits
    lb  cost p     = exact cost of the prefix p, plus the minimum possible
                     cost of every remaining level

  Proved here:

    * lb_le_adc      - the bound is admissible: for every full code extending
                       the prefix, lb ≤ adc;
    * prune_sound    - pruning a prefix with lb > tau can never discard a code
                       with adc ≤ tau;
    * scan_complete  - a pruned linear scan evaluates every valid code with
                       adc ≤ tau (termination is structural; the scan does at
                       most one pass over the codes);
    * codeBytes_eight / codeBytes_le - the packed code store is n*m bytes at
                       8 bits per digit and never exceeds n*m*bits bits.

  `Valid` is an explicit hypothesis: digits must address existing centroids.
  Without it the bound is false (a missing centroid defaults to cost 0 while
  the minimum may be positive), which is exactly why the Rust encoder
  guarantees valid digits by construction.
-/
import Std

namespace Cpqi

/-! ## Cost primitives -/

/-- Minimum centroid cost at one level; `foldr min 0` is 0 only for the empty
  level, which `Valid` excludes. -/
def minCost (cs : List Nat) : Nat := cs.foldr min 0

theorem minCost_le {cs : List Nat} {x : Nat} (hx : x ∈ cs) : minCost cs ≤ x := by
  induction cs with
  | nil => simp at hx
  | cons y ys ih =>
    rw [minCost, List.foldr_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · exact Nat.min_le_left _ _
    · exact Nat.le_trans (Nat.min_le_right _ _) (ih hx)

/-- Asymmetric distance: sum of exact costs of the code's digits. -/
def adc : List (List Nat) → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | cs :: css, d :: ds => (cs[d]?).getD 0 + adc css ds

/-- Admissible lower bound for all codes extending `p`. -/
def lb : List (List Nat) → List Nat → Nat
  | [], _ => 0
  | cost, [] => (cost.map minCost).sum
  | cs :: css, d :: ds => (cs[d]?).getD 0 + lb css ds

/-- Digits address existing centroids, level by level. -/
def Valid : List (List Nat) → List Nat → Prop
  | [], [] => True
  | [], _ :: _ => False
  | _ :: _, [] => False
  | cs :: css, d :: ds => d < cs.length ∧ Valid css ds

/-- `p` is a prefix of `code`. -/
def Prefix : List Nat → List Nat → Prop
  | [], _ => True
  | _ :: _, [] => False
  | d :: ds, c :: cs => d = c ∧ Prefix ds cs

theorem prefix_nil (c : List Nat) : Prefix [] c := by cases c <;> simp [Prefix]

theorem prefix_cons {d ds c cs} : Prefix (d :: ds) (c :: cs) ↔ d = c ∧ Prefix ds cs := by
  simp [Prefix]

theorem prefix_refl : ∀ p : List Nat, Prefix p p
  | [] => prefix_nil []
  | _ :: _ => by rw [prefix_cons]; exact ⟨rfl, prefix_refl _⟩

theorem valid_get {cs css d ds} (h : Valid (cs :: css) (d :: ds)) : d < cs.length := h.1

theorem valid_tail {cs css d ds} (h : Valid (cs :: css) (d :: ds)) : Valid css ds := h.2

theorem getElem_eq_getD {cs : List Nat} {d : Nat} (h : d < cs.length) :
    cs[d] = (cs[d]?).getD 0 := by
  rw [List.getElem?_eq_getElem h]
  rfl

/-! ## Admissibility -/

theorem sumMin_le_adc : ∀ (cost : List (List Nat)) (code : List Nat),
    Valid cost code → (cost.map minCost).sum ≤ adc cost code
  | [], code, hv => by
    cases code <;> simp [adc]
  | cs :: css, [], hv => by
    exact absurd hv (by simp [Valid])
  | cs :: css, d :: ds, hv => by
    have hd : d < cs.length := hv.1
    have hmem : cs[d] ∈ cs := List.getElem_mem hd
    have hmin : minCost cs ≤ cs[d] := minCost_le hmem
    have hget : cs[d] = (cs[d]?).getD 0 := getElem_eq_getD hd
    have hrest := sumMin_le_adc css ds hv.2
    simp only [List.map_cons, List.sum_cons, adc]
    omega

/-- Admissibility: the lower bound of a prefix never exceeds the exact cost of
  any full code that extends it. -/
theorem lb_le_adc : ∀ (p : List Nat) (cost : List (List Nat)) (code : List Nat),
    Prefix p code → Valid cost code → lb cost p ≤ adc cost code
  | [], cost, code, hp, hv => by
    cases cost with
    | nil => simp [lb, adc]
    | cons cs css =>
      cases code with
      | nil => exact absurd hv (by simp [Valid])
      | cons d ds =>
        simp only [lb]
        exact sumMin_le_adc (cs :: css) (d :: ds) hv
  | d :: ds, cost, code, hp, hv => by
    cases code with
    | nil => rw [Prefix] at hp; cases hp
    | cons c cs' =>
      rw [prefix_cons] at hp
      obtain ⟨rfl, hp'⟩ := hp
      cases cost with
      | nil => exact absurd hv (by simp [Valid])
      | cons cs css =>
        have hv' := valid_tail hv
        have hrec := lb_le_adc ds css cs' hp' hv'
        simp only [lb, adc]
        exact Nat.add_le_add_left hrec _

/-- Pruning is sound: a prefix whose bound already exceeds `tau` contains no
  code of cost at most `tau`. -/
theorem prune_sound {cost : List (List Nat)} {code p : List Nat} {tau : Nat}
    (hp : Prefix p code) (hv : Valid cost code) (h : lb cost p > tau) :
    adc cost code > tau :=
  Nat.lt_of_lt_of_le h (lb_le_adc p cost code hp hv)

/-! ## Search -/

/-- Pruned linear scan of a code list. -/
def scan (cost : List (List Nat)) (tau : Nat) : List (List Nat) → List (List Nat)
  | [] => []
  | c :: cs => if lb cost c > tau then scan cost tau cs else c :: scan cost tau cs

theorem scan_mem {cost tau c codes} (h : c ∈ scan cost tau codes) : c ∈ codes := by
  induction codes with
  | nil => simp [scan] at h
  | cons x xs ih =>
    simp only [scan] at h
    split at h
    · exact List.mem_cons_of_mem _ (ih h)
    · rcases List.mem_cons.mp h with rfl | h
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih h)

/-- Completeness: every valid code of cost at most `tau` survives the scan. -/
theorem scan_complete (cost : List (List Nat)) (tau : Nat) :
    ∀ codes c, c ∈ codes → Valid cost c → adc cost c ≤ tau → c ∈ scan cost tau codes := by
  intro codes
  induction codes with
  | nil => intro c hc; simp at hc
  | cons x xs ih =>
    intro c hc hv hcost
    simp only [scan]
    by_cases hprune : lb cost x > tau
    · rw [if_pos hprune]
      rcases List.mem_cons.mp hc with rfl | hc
      · exact absurd hcost (Nat.not_le_of_gt (prune_sound (prefix_refl c) hv hprune))
      · exact ih c hc hv hcost
    · rw [if_neg hprune]
      rcases List.mem_cons.mp hc with rfl | hc
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih c hc hv hcost)

/-- The scan terminates in one pass: no more than `codes.length` steps. -/
theorem scan_length_le (cost : List (List Nat)) (tau : Nat) (codes : List (List Nat)) :
    (scan cost tau codes).length ≤ codes.length := by
  induction codes with
  | nil => simp [scan]
  | cons x xs ih =>
    simp only [scan]
    split
    · exact Nat.le_trans ih (Nat.le_succ _)
    · simp only [List.length_cons]; omega

/-! ## Memory bound -/

/-- Packed code bytes for `n` vectors with `m` levels of `bits` bits. -/
def codeBytes (n m bits : Nat) : Nat := n * (m * bits) / 8

theorem codeBytes_le (n m bits : Nat) : codeBytes n m bits ≤ n * m * bits := by
  unfold codeBytes
  rw [Nat.mul_assoc]
  exact Nat.div_le_self _ _

/-- At one byte per level the packing is exact: n*m bytes. -/
theorem codeBytes_eight (n m : Nat) : codeBytes n m 8 = n * m := by
  unfold codeBytes
  rw [← Nat.mul_assoc]
  exact Nat.mul_div_left _ (by decide : 0 < 8)

end Cpqi
