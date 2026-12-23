/-!
# Rebar 4-Head CQ Discriminative Core: Formal Cost-Model & Safety Proofs

Self-contained, zero-sorry Lean 4 formalization (standard Lean 4 core / `Init` only,
no Mathlib dependency) of four core performance and safety invariants of Rebar:

1. **CQ Bit-Packing & Memory Footprint Bounds** (`group_size = 128`, FP16 group norms):
   exact packed byte/bit counts for CQ2/CQ3/CQ4, exact rational bpw identities
   (`17/8`, `25/8`, `33/8`), compression ratio bounds vs FP32 (`>15×`, `>10×`, `>7.7×`),
   and strict monotonicity for all positive group counts `g > 0`.

2. **Activation-Side Hadamard Rotation Speedup (`⟨qH, x⟩ = ⟨q, xH⟩`)**:
   exact transposition theorem for symmetric matrices over `Int` dot products,
   plus the FLOP/operation-count savings proof (`(M - 1) * (K * logG)` saved
   for every `M > 1`, instantiated for `cq.rs` output dimensions `M = 768` and `M = 2048`).

3. **Single-Pass Discriminative vs Autoregressive Compute Bound & Local Sliding-Window Bound**:
   strict compute advantage of 1-pass discriminative inference over `L`-token
   autoregressive decoding (`L ≥ 2`), linear vs quadratic attention pair bound
   (`T * W < T * T` for `T > W`), and the ModernBERT `global_every = 3` layer schedule
   guaranteeing at least `2/3` local linear-in-`T` attention layers.

4. **Hard Copy-Span Grounding Invariant**:
   formalization of `EvidenceSpan`, `ExtractedCandidate`, `CopyGroundingVerifier`,
   and `PipelineResult`, proving that every accepted output is strictly a verbatim
   slice of its cited evidence span and that fabricated characters or non-slice
   answers are provably rejected (abstained).

## Scope: analytical cost models, not measured hardware performance

Every "performance" theorem below is a consequence of the cost models defined in
this file (byte counts, operation counts, attention-pair counts, and sequential
pass counts). They establish that the modelled arithmetic is correct and that the
stated inequalities follow from the stated assumptions. They do not measure
wall-clock latency, throughput, memory bandwidth, kernel utilization, quantization
error, or end-to-end inference time on hardware, and they do not establish that the
deployed kernels implement these cost models. Measured speedups require
benchmarking the deployed implementation; these theorems are verified analytical
bounds only.
-/

namespace RebarCqPerformance

/-! ## Elementary Arithmetic Helpers (Self-Contained `Init` Only) -/

private theorem mul_pos_of_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  cases a with
  | zero => omega
  | succ a' =>
    cases b with
    | zero => omega
    | succ b' =>
      rw [Nat.mul_succ]
      omega

private theorem mul_lt_mul_left_of_pos {a b c : Nat} (ha : 0 < a) (hbc : b < c) :
    a * b < a * c := by
  have hEq : a * (b + (c - b)) = a * b + a * (c - b) := Nat.mul_add a b (c - b)
  have hc : b + (c - b) = c := by omega
  rw [hc] at hEq
  have hPos : 0 < a * (c - b) := mul_pos_of_pos ha (by omega)
  omega


/-! ## 1. CQ Bit-Packing & Memory Footprint Bounds -/

section CqBitPacking

/-- Number of weights quantized per CQ norm group (`group_size = 128`). -/
def groupSize : Nat := 128

/-- FP16 group norm overhead in bytes (16 bits = 2 bytes per group). -/
def fp16NormBytes : Nat := 2

/-- FP32 weight storage in bytes (32 bits = 4 bytes per weight). -/
def fp32WeightBytes : Nat := 4

/-- Uncompressed FP32 bytes for one 128-weight group (`128 * 4 = 512`). -/
def fp32GroupBytes : Nat := groupSize * fp32WeightBytes

/-- Packed bytes per 128-weight group for `b`-bit CQ plus FP16 group norm. -/
def cqGroupBytes (bitsPerWeight : Nat) : Nat :=
  (groupSize * bitsPerWeight) / 8 + fp16NormBytes

/-- Packed bits per 128-weight group for `b`-bit CQ plus FP16 group norm. -/
def cqGroupBits (bitsPerWeight : Nat) : Nat :=
  cqGroupBytes bitsPerWeight * 8

def cq2GroupBytes : Nat := cqGroupBytes 2
def cq3GroupBytes : Nat := cqGroupBytes 3
def cq4GroupBytes : Nat := cqGroupBytes 4

/-- Total packed bytes across `g` groups for `b`-bit CQ. -/
def cqTotalBytes (bitsPerWeight g : Nat) : Nat :=
  g * cqGroupBytes bitsPerWeight

/-- Total FP32 bytes across `g` groups. -/
def fp32TotalBytes (g : Nat) : Nat :=
  g * fp32GroupBytes

/-- Exact packed byte count for CQ2: `32 + 2 = 34` bytes per 128-weight group. -/
theorem cq2_group_bytes_eq : cq2GroupBytes = 34 := rfl

/-- Exact packed byte count for CQ3: `48 + 2 = 50` bytes per 128-weight group. -/
theorem cq3_group_bytes_eq : cq3GroupBytes = 50 := rfl

/-- Exact packed byte count for CQ4: `64 + 2 = 66` bytes per 128-weight group. -/
theorem cq4_group_bytes_eq : cq4GroupBytes = 66 := rfl

/-- Exact FP32 byte count per 128-weight group: `512` bytes. -/
theorem fp32_group_bytes_eq : fp32GroupBytes = 512 := rfl

/-- Exact bit counts per 128-weight group (`272`, `400`, `528` bits). -/
theorem cq2_group_bits_eq : cqGroupBits 2 = 272 := rfl
theorem cq3_group_bits_eq : cqGroupBits 3 = 400 := rfl
theorem cq4_group_bits_eq : cqGroupBits 4 = 528 := rfl

/-- Effective bits per weight for CQ2: `272 / 128 = 17 / 8 = 2.125` bpw. -/
theorem cq2_effective_bpw_exact : cqGroupBits 2 * 8 = 17 * groupSize := rfl

/-- Effective bits per weight for CQ3: `400 / 128 = 25 / 8 = 3.125` bpw. -/
theorem cq3_effective_bpw_exact : cqGroupBits 3 * 8 = 25 * groupSize := rfl

/-- Effective bits per weight for CQ4: `528 / 128 = 33 / 8 = 4.125` bpw. -/
theorem cq4_effective_bpw_exact : cqGroupBits 4 * 8 = 33 * groupSize := rfl

/-- CQ2 achieves strictly greater than 15× compression over FP32 (`15 * 34 = 510 < 512`). -/
theorem cq2_compression_gt_15x : 15 * cq2GroupBytes < fp32GroupBytes := by decide

/-- CQ3 achieves strictly greater than 10× compression over FP32 (`10 * 50 = 500 < 512`). -/
theorem cq3_compression_gt_10x : 10 * cq3GroupBytes < fp32GroupBytes := by decide

/-- CQ4 achieves strictly greater than 7× compression over FP32 (`7 * 66 = 462 < 512`). -/
theorem cq4_compression_gt_7x : 7 * cq4GroupBytes < fp32GroupBytes := by decide

/-- CQ4 achieves strictly greater than 7.7× compression over FP32 (`77 * 66 = 5082 < 5120`). -/
theorem cq4_compression_gt_7_7x : 77 * cq4GroupBytes < 10 * fp32GroupBytes := by decide

/-- Scaling the modelled compression bounds to any positive group count `g > 0`. -/
theorem cq2_total_compression_gt_15x (g : Nat) (hg : 0 < g) :
    15 * cqTotalBytes 2 g < fp32TotalBytes g := by
  simp only [cqTotalBytes, fp32TotalBytes, cqGroupBytes, fp32GroupBytes,
    groupSize, fp16NormBytes, fp32WeightBytes]
  omega

theorem cq3_total_compression_gt_10x (g : Nat) (hg : 0 < g) :
    10 * cqTotalBytes 3 g < fp32TotalBytes g := by
  simp only [cqTotalBytes, fp32TotalBytes, cqGroupBytes, fp32GroupBytes,
    groupSize, fp16NormBytes, fp32WeightBytes]
  omega

theorem cq4_total_compression_gt_7_7x (g : Nat) (hg : 0 < g) :
    77 * cqTotalBytes 4 g < 10 * fp32TotalBytes g := by
  simp only [cqTotalBytes, fp32TotalBytes, cqGroupBytes, fp32GroupBytes,
    groupSize, fp16NormBytes, fp32WeightBytes]
  omega

/-- Monotonicity of memory footprints for any positive group count `g > 0`:
    `cq2_bytes ≤ cq3_bytes ≤ cq4_bytes < fp32_bytes`. -/
theorem cq_footprint_monotonicity (g : Nat) (hg : 0 < g) :
    cqTotalBytes 2 g ≤ cqTotalBytes 3 g ∧
    cqTotalBytes 3 g ≤ cqTotalBytes 4 g ∧
    cqTotalBytes 4 g < fp32TotalBytes g := by
  simp only [cqTotalBytes, fp32TotalBytes, cqGroupBytes, fp32GroupBytes,
    groupSize, fp16NormBytes, fp32WeightBytes]
  omega

/-- Strict monotonicity of memory footprints for any positive group count `g > 0`:
    `cq2_bytes < cq3_bytes < cq4_bytes < fp32_bytes`. -/
theorem cq_footprint_strict_monotonicity (g : Nat) (hg : 0 < g) :
    cqTotalBytes 2 g < cqTotalBytes 3 g ∧
    cqTotalBytes 3 g < cqTotalBytes 4 g ∧
    cqTotalBytes 4 g < fp32TotalBytes g := by
  simp only [cqTotalBytes, fp32TotalBytes, cqGroupBytes, fp32GroupBytes,
    groupSize, fp16NormBytes, fp32WeightBytes]
  omega

end CqBitPacking


/-! ## 2. Activation-Side Hadamard Rotation Speedup (`⟨qH, x⟩ = ⟨q, xH⟩`) -/

section HadamardRotation

/-- Finite sum `∑_{i=0}^{n-1} f i` over `Int`. -/
def sumN : Nat → (Nat → Int) → Int
  | 0, _     => 0
  | n + 1, f => sumN n f + f n

private theorem sumN_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) :
    sumN n f = sumN n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumN]
    rw [ih (fun i hi => h i (by omega)), h k (by omega)]

private theorem sumN_zero (n : Nat) : sumN n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumN, ih]
    rfl

private theorem sumN_add (n : Nat) (f g : Nat → Int) :
    sumN n (fun i => f i + g i) = sumN n f + sumN n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumN, ih]
    omega

private theorem sumN_mul_left (c : Int) (n : Nat) (f : Nat → Int) :
    sumN n (fun i => c * f i) = c * sumN n f := by
  induction n with
  | zero =>
    simp only [sumN]
    exact (Int.mul_zero c).symm
  | succ k ih =>
    simp only [sumN, ih]
    exact (Int.mul_add c (sumN k f) (f k)).symm

private theorem sumN_mul_right (c : Int) (n : Nat) (f : Nat → Int) :
    sumN n (fun i => f i * c) = sumN n f * c := by
  induction n with
  | zero =>
    simp only [sumN]
    exact (Int.zero_mul c).symm
  | succ k ih =>
    simp only [sumN, ih]
    exact (Int.add_mul (sumN k f) (f k) c).symm

private theorem sumN_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumN m (fun i => sumN n (fun j => f i j)) =
    sumN n (fun j => sumN m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumN]
    exact (sumN_zero n).symm
  | succ k ih =>
    simp only [sumN]
    rw [ih, sumN_add]

/-- Inner product `⟨u, v⟩ = ∑_{i=0}^{n-1} u i * v i` over `Int`. -/
def dot (n : Nat) (u v : Nat → Int) : Int :=
  sumN n (fun i => u i * v i)

/-- Matrix-vector product `(H v)_i = ∑_{j=0}^{n-1} H i j * v j`. -/
def matvec (n : Nat) (H : Nat → Nat → Int) (v : Nat → Int) : Nat → Int :=
  fun i => sumN n (fun j => H i j * v j)

/-- Symmetry predicate for a matrix `H` (satisfied by Walsh-Hadamard matrices). -/
def IsSymmetric (H : Nat → Nat → Int) : Prop :=
  ∀ i j, H i j = H j i

/-- Core algebraic identity justifying activation-side Hadamard rotation:
    for any symmetric matrix `H` (such as a block Walsh-Hadamard transform),
    `⟨H q, x⟩ = ⟨q, H x⟩`. -/
theorem dot_matvec_symmetric (n : Nat) (H : Nat → Nat → Int) (q x : Nat → Int)
    (hSym : IsSymmetric H) :
    dot n (matvec n H q) x = dot n q (matvec n H x) := by
  calc
    dot n (matvec n H q) x
      = sumN n (fun i => sumN n (fun j => H i j * q j) * x i) := rfl
    _ = sumN n (fun i => sumN n (fun j => (H i j * q j) * x i)) := by
        apply sumN_congr
        intro i _
        exact (sumN_mul_right (x i) n (fun j => H i j * q j)).symm
    _ = sumN n (fun j => sumN n (fun i => (H i j * q j) * x i)) :=
        sumN_swap n n (fun i j => (H i j * q j) * x i)
    _ = sumN n (fun j => sumN n (fun i => q j * (H j i * x i))) := by
        apply sumN_congr
        intro j _
        apply sumN_congr
        intro i _
        rw [hSym i j, Int.mul_comm (H j i) (q j), Int.mul_assoc]
    _ = sumN n (fun j => q j * sumN n (fun i => H j i * x i)) := by
        apply sumN_congr
        intro j _
        exact sumN_mul_left (q j) n (fun i => H j i * x i)
    _ = dot n q (matvec n H x) := rfl

/-- Operation count for rotating `M` weight rows of dimension `K` with `logG`
    butterfly stages, in the operation-count cost model.

    The unit is one butterfly-stage element operation (an add/subtract), so
    `K * logG` per row is the FWHT add count when `logG = log2 group_size` and
    `K` is a multiple of `group_size`. These are modelled counts, not FLOPs
    measured on hardware. -/
def weightSideHadamardOps (M K logG : Nat) : Nat :=
  M * (K * logG)

/-- Operation count for rotating the single input activation vector `x` once,
    in the same butterfly-stage element-operation unit. -/
def activationSideHadamardOps (K logG : Nat) : Nat :=
  1 * (K * logG)

/-- Exact operation-count savings in the cost model: rotating `x` once saves
    `(M - 1) * (K * logG)` butterfly operations. This is not a latency
    measurement. -/
theorem hadamard_activation_side_savings (M K logG : Nat) (hM : 1 ≤ M) :
    weightSideHadamardOps M K logG =
      activationSideHadamardOps K logG + (M - 1) * (K * logG) := by
  cases M with
  | zero => omega
  | succ m =>
    simp only [weightSideHadamardOps, activationSideHadamardOps, Nat.add_sub_cancel]
    rw [Nat.add_mul, Nat.add_comm]

/-- Strict operation-count advantage for every output row count `M > 1` (with
    `K > 0`, `logG > 0`). This bounds modelled work, not measured runtime. -/
theorem hadamard_activation_side_strict_lt (M K logG : Nat)
    (hM : 1 < M) (hK : 0 < K) (hLog : 0 < logG) :
    activationSideHadamardOps K logG < weightSideHadamardOps M K logG := by
  have hSav := hadamard_activation_side_savings M K logG (by omega)
  have hPos : 0 < (M - 1) * (K * logG) := mul_pos_of_pos (by omega) (mul_pos_of_pos hK hLog)
  omega

/-- Concrete `cqbench.rs` instantiations (`group_size = 128 = 2^7`, `K = 768`,
    `M = 768` or `2048`; the shapes are `768x768` and `2048x768`). -/
theorem hadamard_savings_M768 :
    weightSideHadamardOps 768 768 7 - activationSideHadamardOps 768 7 = 767 * (768 * 7) := by
  decide

theorem hadamard_savings_M2048 :
    weightSideHadamardOps 2048 768 7 - activationSideHadamardOps 768 7 = 2047 * (768 * 7) := by
  decide

/-- Operation-count ratio for `M = 768`: the weight-side model performs `768`
    times the activation-side model. A ratio of modelled operations, not a
    measured speedup. Production weights are rotated once when quantized
    (`CqMatrix::quantize`), so this compares cost models rather than two
    per-inference workloads. -/
theorem hadamard_speedup_factor_M768 :
    768 * activationSideHadamardOps 768 7 = weightSideHadamardOps 768 768 7 := by
  decide

/-- Operation-count ratio for `M = 2048`, again in the cost model only. -/
theorem hadamard_speedup_factor_M2048 :
    2048 * activationSideHadamardOps 768 7 = weightSideHadamardOps 2048 768 7 := by
  decide

end HadamardRotation


/-! ## 3. Single-Pass Discriminative vs Autoregressive & Local Sliding-Window Bounds -/

section ComputeAndAttentionBounds

/-- Cost of a single-pass discriminative encoder forward pass. -/
def discriminativeCost (passCost : Nat) : Nat :=
  passCost

/-- Cost of `L`-token autoregressive decoding (`L` sequential forward passes). -/
def autoregressiveCost (L passCost : Nat) : Nat :=
  L * passCost

/-- Exact compute savings of 1-pass discriminative inference over `L`-token decode
    in the per-pass cost model (`autoregressiveCost` charges `L` identical passes). -/
theorem discriminative_savings_exact (L passCost : Nat) (hL : 1 ≤ L) :
    autoregressiveCost L passCost =
      discriminativeCost passCost + (L - 1) * passCost := by
  cases L with
  | zero => omega
  | succ m =>
    simp only [autoregressiveCost, discriminativeCost, Nat.add_sub_cancel]
    rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

/-- For `L ≥ 2` and positive pass cost, the modelled single-pass compute is strictly
    less than the modelled autoregressive decode compute by `(L - 1) * passCost`.
    The model assumes identical per-pass cost; it does not measure real decode time. -/
theorem discriminative_lt_autoregressive (L passCost : Nat)
    (hL : 2 ≤ L) (hP : 0 < passCost) :
    discriminativeCost passCost < autoregressiveCost L passCost ∧
    autoregressiveCost L passCost - discriminativeCost passCost = (L - 1) * passCost := by
  have hEq := discriminative_savings_exact L passCost (by omega)
  have hPos : 0 < (L - 1) * passCost := mul_pos_of_pos (by omega) hP
  omega

/-- ModernBERT local sliding-window width (`W = 128`). -/
def localWindowSize : Nat := 128

/-- ModernBERT global attention stride (`global_every = 3`). -/
def globalEvery : Nat := 3

/-- Attention pair count for linear sliding-window attention (`T * W`). -/
def localAttentionPairs (T W : Nat) : Nat :=
  T * W

/-- Attention pair count for full quadratic global attention (`T * T`). -/
def globalAttentionPairs (T : Nat) : Nat :=
  T * T

/-- Whenever sequence length exceeds the local window (`T > W`), the modelled local
    sliding-window attention evaluates strictly fewer query-key pairs than the
    modelled full quadratic attention (`T * W` vs `T * T`). Pair counts only, not
    measured attention time. -/
theorem local_attention_lt_global (T W : Nat) (hTW : W < T) :
    localAttentionPairs T W < globalAttentionPairs T := by
  simp only [localAttentionPairs, globalAttentionPairs]
  exact mul_lt_mul_left_of_pos (by omega) hTW

/-- Concrete ModernBERT window (`W = 128`) bound for any sequence `T > 128`. -/
theorem modernbert_local_lt_global (T : Nat) (hT : localWindowSize < T) :
    localAttentionPairs T localWindowSize < globalAttentionPairs T :=
  local_attention_lt_global T localWindowSize hT

/-- Number of global attention layers in an `n`-layer encoder where every 3rd layer
    (`(idx + 1) % 3 = 0`) uses global attention. -/
def countGlobalLayers : Nat → Nat
  | 0     => 0
  | n + 1 => countGlobalLayers n + if (n + 1) % globalEvery = 0 then 1 else 0

/-- Number of local linear-in-`T` sliding-window attention layers in an `n`-layer encoder. -/
def countLocalLayers : Nat → Nat
  | 0     => 0
  | n + 1 => countLocalLayers n + if (n + 1) % globalEvery = 0 then 0 else 1

/-- Every layer is either local or global. -/
theorem local_plus_global_layers (n : Nat) :
    countLocalLayers n + countGlobalLayers n = n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [countLocalLayers, countGlobalLayers]
    by_cases h : (k + 1) % globalEvery = 0
    · simp [h]; omega
    · simp [h]; omega

/-- Closed form for global layer count: `countGlobalLayers n = n / 3`. -/
theorem countGlobalLayers_eq_div (n : Nat) :
    countGlobalLayers n = n / 3 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [countGlobalLayers, globalEvery, ih]
    by_cases h : (k + 1) % 3 = 0
    · simp [h]; omega
    · simp [h]; omega

/-- Closed form for local layer count: `countLocalLayers n = n - n / 3`. -/
theorem countLocalLayers_eq_sub_div (n : Nat) :
    countLocalLayers n = n - n / 3 := by
  have hSum := local_plus_global_layers n
  have hGlob := countGlobalLayers_eq_div n
  omega

/-- With `global_every = 3`, at least `2/3` of all layers use linear-in-`T` local
    sliding-window attention (`2 * n ≤ 3 * countLocalLayers n`). -/
theorem at_least_two_thirds_local_layers (n : Nat) :
    2 * n ≤ 3 * countLocalLayers n := by
  rw [countLocalLayers_eq_sub_div]
  omega

/-- Total attention pairs across `n` alternating layers vs `n` all-global layers. -/
def alternatingAttentionPairs (n T W : Nat) : Nat :=
  countLocalLayers n * localAttentionPairs T W +
  countGlobalLayers n * globalAttentionPairs T

def allGlobalAttentionPairs (n T : Nat) : Nat :=
  n * globalAttentionPairs T

/-- For any non-empty encoder (`n ≥ 1`) and sequence `T > W`, the modelled alternating
    local/global attention evaluates strictly fewer total attention pairs than the
    modelled all-global attention. -/
theorem alternating_attention_lt_all_global (n T W : Nat) (hn : 1 ≤ n) (hTW : W < T) :
    alternatingAttentionPairs n T W < allGlobalAttentionPairs n T := by
  have hLocalPos : 0 < countLocalLayers n := by
    rw [countLocalLayers_eq_sub_div]
    omega
  have hPairLt : localAttentionPairs T W < globalAttentionPairs T :=
    local_attention_lt_global T W hTW
  have hTermLt :
      countLocalLayers n * localAttentionPairs T W <
      countLocalLayers n * globalAttentionPairs T :=
    mul_lt_mul_left_of_pos hLocalPos hPairLt
  have hDecomp :
      allGlobalAttentionPairs n T =
        countLocalLayers n * globalAttentionPairs T +
        countGlobalLayers n * globalAttentionPairs T := by
    simp only [allGlobalAttentionPairs]
    rw [← Nat.add_mul, local_plus_global_layers]
  simp only [alternatingAttentionPairs]
  omega

end ComputeAndAttentionBounds


/-! ## 4. Hard Copy-Span Grounding Invariant -/

section CopySpanGrounding

/-- Contiguous slice `src[start..stop)` over a character sequence. -/
def slice (src : List Char) (start stop : Nat) : List Char :=
  (src.drop start).take (stop - start)

private theorem list_length_drop {α : Type} :
    ∀ (n : Nat) (l : List α), (l.drop n).length = l.length - n
  | 0, _         => by simp [List.drop]
  | _ + 1, []    => by simp [List.drop]
  | n + 1, _ :: as => by
    simp only [List.drop, List.length]
    rw [list_length_drop n as]
    omega

private theorem list_length_take_of_le {α : Type} :
    ∀ (n : Nat) (l : List α), n ≤ l.length → (l.take n).length = n
  | 0, _, _         => rfl
  | _ + 1, [], h    => by simp [List.length] at h
  | n + 1, _ :: as, h => by
    simp only [List.take, List.length] at h ⊢
    rw [list_length_take_of_le n as (by omega)]

private theorem mem_of_mem_take {α : Type} {c : α} :
    ∀ {n : Nat} {l : List α}, c ∈ l.take n → c ∈ l
  | 0, _, h         => by simp [List.take] at h
  | _ + 1, [], h    => by simp [List.take] at h
  | _ + 1, _ :: _, h => by
    simp only [List.take, List.mem_cons] at h ⊢
    cases h with
    | inl heq  => exact Or.inl heq
    | inr hmem => exact Or.inr (mem_of_mem_take hmem)

private theorem mem_of_mem_drop {α : Type} {c : α} :
    ∀ {n : Nat} {l : List α}, c ∈ l.drop n → c ∈ l
  | 0, _, h         => h
  | _ + 1, [], h    => by simp [List.drop] at h
  | _ + 1, _ :: _, h => by
    simp only [List.drop] at h
    exact List.mem_cons_of_mem _ (mem_of_mem_drop h)

/-- Cited source evidence span from the retrieved document. -/
structure EvidenceSpan where
  docId : Nat
  src   : List Char
  deriving Repr, DecidableEq

/-- Candidate answer extracted by the discriminative span head. -/
structure ExtractedCandidate where
  text      : List Char
  spanStart : Nat
  spanEnd   : Nat
  deriving Repr, DecidableEq

namespace CopyGroundingVerifier

/-- Hard copy-span grounding acceptance predicate:
    the span bounds are valid (`start ≤ end ≤ src.length`) and the candidate text
    matches `slice ev.src start end` verbatim. -/
def accepts (ev : EvidenceSpan) (cand : ExtractedCandidate) : Prop :=
  cand.spanStart ≤ cand.spanEnd ∧
  cand.spanEnd ≤ ev.src.length ∧
  cand.text = slice ev.src cand.spanStart cand.spanEnd

instance (ev : EvidenceSpan) (cand : ExtractedCandidate) :
    Decidable (accepts ev cand) := by
  unfold accepts
  infer_instance

/-- Executable boolean verifier equivalent to `accepts`. -/
def verify (ev : EvidenceSpan) (cand : ExtractedCandidate) : Bool :=
  decide (accepts ev cand)

theorem verify_iff_accepts (ev : EvidenceSpan) (cand : ExtractedCandidate) :
    verify ev cand = true ↔ accepts ev cand :=
  decide_eq_true_iff

end CopyGroundingVerifier

/-- Verified pipeline output: either abstains, or carries a candidate together
    with a proof that it passes `CopyGroundingVerifier.accepts`. -/
inductive PipelineResult (ev : EvidenceSpan) where
  | abstain  : PipelineResult ev
  | accepted (cand : ExtractedCandidate)
             (hGrounded : CopyGroundingVerifier.accepts ev cand) : PipelineResult ev

/-- Gated pipeline execution: returns `.accepted` iff copy-grounding verification succeeds. -/
def runPipeline (ev : EvidenceSpan) (cand : ExtractedCandidate) : PipelineResult ev :=
  if h : CopyGroundingVerifier.accepts ev cand then
    PipelineResult.accepted cand h
  else
    PipelineResult.abstain

/-- Main safety invariant: any accepted `PipelineResult` carries an answer that is
    strictly a verbatim slice of its cited evidence span within valid bounds. -/
theorem accepted_is_verbatim_slice (ev : EvidenceSpan) (res : PipelineResult ev) :
    ∀ cand hGrounded, res = PipelineResult.accepted cand hGrounded →
      cand.spanStart ≤ cand.spanEnd ∧
      cand.spanEnd ≤ ev.src.length ∧
      cand.text = slice ev.src cand.spanStart cand.spanEnd := by
  intro cand hGrounded _
  exact hGrounded

/-- Any accepted candidate has length equal to `spanEnd - spanStart` and bounded by `ev.src.length`. -/
theorem accepted_length_bounds (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hAcc : CopyGroundingVerifier.accepts ev cand) :
    cand.text.length = cand.spanEnd - cand.spanStart ∧
    cand.text.length ≤ ev.src.length := by
  have ⟨hLe, hEnd, hEq⟩ := hAcc
  have hDropLen : (ev.src.drop cand.spanStart).length = ev.src.length - cand.spanStart :=
    list_length_drop cand.spanStart ev.src
  have hWidthLe : cand.spanEnd - cand.spanStart ≤ (ev.src.drop cand.spanStart).length := by
    omega
  have hSliceLen : (slice ev.src cand.spanStart cand.spanEnd).length =
      cand.spanEnd - cand.spanStart :=
    list_length_take_of_le (cand.spanEnd - cand.spanStart) (ev.src.drop cand.spanStart) hWidthLe
  rw [hEq, hSliceLen]
  omega

/-- No character fabrication: every character in an accepted answer appears in `ev.src`. -/
theorem accepted_no_char_fabrication (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hAcc : CopyGroundingVerifier.accepts ev cand) :
    ∀ c, c ∈ cand.text → c ∈ ev.src := by
  have ⟨_, _, hEq⟩ := hAcc
  intro c hc
  rw [hEq] at hc
  exact mem_of_mem_drop (mem_of_mem_take hc)

/-- Impossibility of fabricating out-of-evidence characters: any candidate containing
    a character not in `ev.src` is rejected and forces pipeline abstention. -/
theorem fabricated_char_rejected (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (c : Char) (hInCand : c ∈ cand.text) (hNotInEv : c ∉ ev.src) :
    ¬ CopyGroundingVerifier.accepts ev cand ∧
    runPipeline ev cand = PipelineResult.abstain := by
  have hNotAcc : ¬ CopyGroundingVerifier.accepts ev cand := by
    intro hAcc
    exact hNotInEv (accepted_no_char_fabrication ev cand hAcc c hInCand)
  exact ⟨hNotAcc, by rw [runPipeline, dite_eq_right hNotAcc]⟩

/-- Impossibility of fabricating text longer than the cited evidence span. -/
theorem longer_than_evidence_rejected (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hLong : ev.src.length < cand.text.length) :
    ¬ CopyGroundingVerifier.accepts ev cand ∧
    runPipeline ev cand = PipelineResult.abstain := by
  have hNotAcc : ¬ CopyGroundingVerifier.accepts ev cand := by
    intro hAcc
    have hBound := (accepted_length_bounds ev cand hAcc).2
    omega
  exact ⟨hNotAcc, by rw [runPipeline, dite_eq_right hNotAcc]⟩

/-- Impossibility of fabricating any text that is not a verbatim slice of `ev.src`. -/
theorem non_slice_rejected (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hNonSlice : ∀ s e, s ≤ e → e ≤ ev.src.length → cand.text ≠ slice ev.src s e) :
    ¬ CopyGroundingVerifier.accepts ev cand ∧
    runPipeline ev cand = PipelineResult.abstain := by
  have hNotAcc : ¬ CopyGroundingVerifier.accepts ev cand := by
    intro hAcc
    have ⟨hLe, hEnd, hEq⟩ := hAcc
    exact hNonSlice cand.spanStart cand.spanEnd hLe hEnd hEq
  exact ⟨hNotAcc, by rw [runPipeline, dite_eq_right hNotAcc]⟩

end CopySpanGrounding

end RebarCqPerformance
