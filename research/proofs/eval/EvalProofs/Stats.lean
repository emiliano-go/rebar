/-
  Finite probability computations behind the judge statistics.

  `condorcet_three_quarter` enumerates the eight error patterns of three
  independent judges whose error probability is 1/4. A pattern with e errors has
  probability (1/4)^e (3/4)^(3-e); multiplying by 4^3 = 64 gives weight
  3^(3-e). The total weight of patterns where the majority is wrong is 10, i.e.
  majority error 10/64, matching 3p^2 - 2p^3 at p = 1/4.

  The two binomial endpoint facts are the exact McNemar computations for five
  and six net wins at one-sided .05: 2/32 > 1/20 and 2/64 < 1/20.
-/
namespace EvalProofs

def majority (a b c : Bool) : Bool := (a && b) || (a && c) || (b && c)

def patterns : List (Bool × Bool × Bool) :=
  [(true, true, true), (true, true, false), (true, false, true), (true, false, false),
   (false, true, true), (false, true, false), (false, false, true), (false, false, false)]

def errCount (p : Bool × Bool × Bool) : Nat :=
  (if p.1 then 1 else 0) + (if p.2.1 then 1 else 0) + (if p.2.2 then 1 else 0)

def errWeight (p : Bool × Bool × Bool) : Nat := 3 ^ (3 - errCount p)

/-- Binomial coefficient, defined locally because core Lean has no `Nat.choose`. -/
def binomial : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binomial n k + binomial n (k + 1)

theorem condorcet_three_quarter :
    (patterns.map (fun p => if majority p.1 p.2.1 p.2.2 then errWeight p else 0)).sum = 10 := by
  decide

theorem five_net_wins_not_significant : 2 * binomial 5 0 * 20 ≥ 2 ^ 5 := by decide

theorem six_net_wins_significant : 2 * binomial 6 0 * 20 ≤ 2 ^ 6 := by decide

end EvalProofs
