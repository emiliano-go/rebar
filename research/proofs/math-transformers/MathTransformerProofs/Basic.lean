import Mathlib

/-!
  Finite algebraic lemmas behind the second-moment (PSD) attention memory.

  `psd_feature_identity`: the degree-two rank-one feature map `k ↦ k kᵀ`
  represents the squared dot product exactly, i.e. the PSD memory is a
  genuine kernel memory with kernel `(q·k)²`.

  `interference_minimised_by_isotropic`: for a key covariance with
  eigenvalues `λ`, the expected squared degree-two interference is
  proportional to `∑ λ²` while the state size is fixed by `∑ λ`.
  Cauchy–Schwarz gives `(∑ λ)² ≤ d ∑ λ²`, so the isotropic spectrum is
  the minimiser and the excess factor is exactly the anisotropy
  `A = d ∑ λ² / (∑ λ)² ≥ 1`.
-/

open Finset

namespace MathTransformerProofs

theorem psd_feature_identity {d : ℕ} (q k : Fin d → ℝ) :
    (∑ i, q i * k i) ^ 2 = ∑ i, ∑ j, (q i * q j) * (k i * k j) := by
  rw [sq, sum_mul_sum]
  refine sum_congr rfl ?_
  intro i _
  refine sum_congr rfl ?_
  intro j _
  ring

theorem interference_minimised_by_isotropic {d : ℕ} (lam : Fin d → ℝ) :
    (∑ i, lam i) ^ 2 ≤ d * ∑ i, lam i ^ 2 := by
  have h := sq_sum_le_card_mul_sum_sq (s := univ) (f := lam)
  simpa [Finset.card_univ, Fintype.card_fin] using h

end MathTransformerProofs

namespace MathTransformerProofs

/-- The trace of a finite matrix is bounded by its Frobenius norm:
`(sum_a S_aa)^2 <= d * sum_a sum_b S_ab^2`.  This is the load-bearing
inequality of the Welch bound on the coherence of `T` unit vectors in `R^d`:
applied to the Gram matrix `S_ab = sum_i u_i,a u_i,b` (trace `T`, Frobenius
square at least `T^2/d`) it gives `mu^2 >= (T-d)/(d(T-1))`. -/
theorem trace_sq_le_card_mul_frobenius {d : ℕ} (S : Fin d → Fin d → ℝ) :
    (∑ a, S a a) ^ 2 ≤ d * ∑ a, ∑ b, S a b ^ 2 := by
  have h1 : (∑ a, S a a) ^ 2 ≤ d * ∑ a, S a a ^ 2 :=
    interference_minimised_by_isotropic (fun a => S a a)
  have h2 : ∑ a, S a a ^ 2 ≤ ∑ a, ∑ b, S a b ^ 2 := by
    refine sum_le_sum ?_
    intro a _
    exact single_le_sum (fun b _ => sq_nonneg (S a b)) (mem_univ a)
  have h3 : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
  exact le_trans h1 (mul_le_mul_of_nonneg_left h2 h3)



/-- The final algebra of the Welch bound: a bound
`T^2 <= d (T + T (T-1) M)` on the Gram matrix of `T` unit vectors in `R^d`
implies `M >= (T-d)/(d(T-1))`. -/
theorem welch_algebra {d T : ℕ} {M : ℝ} (hd : 0 < d) (hT : 1 < T)
    (h : (T : ℝ) ^ 2 ≤ (d : ℝ) * ((T : ℝ) + (T : ℝ) * ((T : ℝ) - 1) * M)) :
    ((T : ℝ) - (d : ℝ)) / ((d : ℝ) * ((T : ℝ) - 1)) ≤ M := by
  have hd' : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hT' : (1 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have hT0 : (0 : ℝ) < (T : ℝ) := by linarith
  rw [div_le_iff₀ (by positivity)]
  nlinarith



/-- The degree-two PSD kernel Gram `G_ij = (k_i . k_j)^2` is positive
semidefinite: it is the Gram matrix of the rank-one features `k_i k_i^T`. -/
theorem psd_kernel_posSemidef {N d : ℕ} (K : Fin N → Fin d → ℝ) :
    Matrix.PosSemidef (Matrix.of fun i j => (∑ a, K i a * K j a) ^ 2) := by
  have h : (Matrix.of fun i j => (∑ a, K i a * K j a) ^ 2)
      = (Matrix.of fun (i : Fin N) (p : Fin d × Fin d) => K i p.1 * K i p.2) *
        Matrix.conjTranspose
          (Matrix.of fun (i : Fin N) (p : Fin d × Fin d) => K i p.1 * K i p.2) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.of_apply, Matrix.conjTranspose_apply,
      star_trivial, Fintype.sum_prod_type, psd_feature_identity]
  rw [h]
  exact Matrix.posSemidef_self_mul_conjTranspose _



/-- Exact capacity is bounded by the feature dimension, not by the input
width: if an `M`-feature linear read `F * W` stores `N` independent value
patterns (`rank = N`), then `N <= M`. -/
theorem exact_capacity_le_feature_dim {N M dv : ℕ}
    (F : Matrix (Fin N) (Fin M) ℝ) (W : Matrix (Fin M) (Fin dv) ℝ)
    (h : (F * W).rank = N) : N ≤ M := by
  rw [← h]
  exact (Matrix.rank_mul_le_left F W).trans (by
    simpa using Matrix.rank_le_card_width F)



/-- The orthant random feature `exp(beta x - beta c / 2)` tends to the
constant `1` as the inverse bandwidth `beta` tends to zero: at zero bandwidth
the kernel is rank one and stores nothing. -/
theorem orthant_feature_tendsto_one (x c : ℝ) :
    Filter.Tendsto (fun β : ℝ => Real.exp (β * x - β * c / 2)) (nhds 0) (nhds 1) := by
  have hfun : (fun β : ℝ => Real.exp (β * x - β * c / 2))
      = fun β => Real.exp (β * (x - c / 2)) := by
    funext β
    ring_nf
  rw [hfun]
  have h : Filter.Tendsto (fun β : ℝ => β * (x - c / 2)) (nhds 0) (nhds 0) := by
    have hc : Filter.Tendsto (fun β : ℝ => β * (x - c / 2)) (nhds 0)
        (nhds (0 * (x - c / 2))) :=
      (continuous_id.mul continuous_const).tendsto 0
    simpa using hc
  have h2 := Real.continuous_exp.continuousAt.tendsto.comp h
  simpa [Function.comp_def] using h2



/-- Common-scale version of the bandwidth limit: if every feature dimension
has bandwidth `t * g_r`, the feature product tends to one as `t -> 0`. -/
theorem orthant_common_scale_tendsto_one {d : ℕ} (g : Fin d → ℝ) :
    Filter.Tendsto (fun t : ℝ => Real.exp (t * ∑ a, g a)) (nhds 0) (nhds 1) := by
  have h := orthant_feature_tendsto_one (∑ a, g a) 0
  simpa using h

/-- At zero bandwidth the normalised orthant kernel is the all-ones matrix,
which has rank at most one: it can store at most one association. -/
theorem rank_one_kernel_le {N : ℕ} :
    (Matrix.of (fun (_ _ : Fin N) => (1 : ℝ))).rank ≤ 1 := by
  have h : Matrix.of (fun (_ _ : Fin N) => (1 : ℝ))
      = Matrix.vecMulVec (fun _ => (1 : ℝ)) (fun _ => (1 : ℝ)) := by
    ext i j
    simp [Matrix.vecMulVec]
  rw [h]
  exact Matrix.rank_vecMulVec_le _ _

end MathTransformerProofs
