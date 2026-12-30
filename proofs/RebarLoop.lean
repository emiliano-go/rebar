/-!
# The big loop's own decisions

Lean 4, `Init` only, no `sorry`, no `axiom`.

The organs and the heads are treated as adversaries: a move may report any `Seen`, a head may
say any `Act`, in any order, for as long as it likes. The theorems hold for every such turn.
The Python twin is `organ/graph/rules.py`, which `organ/graph/big_loop.py` calls;
`tests/test_loop_rules_lean.py` runs both on the same random turns.

What this does not prove: that an organ's answer is right, or that a head judges well.
-/

namespace RebarLoop

def maxMoves : Nat := 12
def maxRounds : Nat := 12

inductive Act where
  | pass | repair | same | cont | finish | clarify | abstain
  deriving DecidableEq, Repr

structure Tally where
  moves : Nat
  rounds : Nat
  claimed : Bool
  wrote : Bool
  deriving DecidableEq, Repr

structure Seen where
  passed : Bool
  changed : Bool
  lacks : Bool
  again : Bool
  quiet : Bool
  more : Bool
  passedOn : Bool
  done : Bool
  asks : Bool
  wants : Bool
  owns : Bool
  said : Act

def mayRound (t : Tally) : Bool := decide (t.moves < maxMoves) && decide (t.rounds < maxRounds)

def mayRun (t : Tally) (owns several : Bool) : Bool :=
  decide (t.moves < maxMoves) &&
    !(owns && (t.claimed || several || decide (1 < t.rounds) || t.wrote))

/-- What code can tell without judging the answer; `none` leaves it to the head. -/
def ruled (s : Seen) : Option Act :=
  if s.asks then some .clarify
  else if s.wants && !s.changed then some .cont
  else if s.owns then some .finish
  else if !s.done then some .cont
  else if s.changed then some .finish else none

/-- Where the part stands now, what to do, and whether what the move saved is taken back. -/
def settle (t : Tally) (s : Seen) : Tally × Act × Bool :=
  if s.passed then (t, .pass, s.changed)
  else if s.lacks || (s.changed && t.wrote) then ({ t with moves := t.moves + 1 }, .repair, true)
  else
    let t := { t with claimed := t.claimed || !(s.quiet || s.passedOn || s.more) }
    if s.again then (t, .same, true)
    else
      let t := { t with moves := t.moves + (if s.quiet then 0 else 1) }
      if s.quiet || s.more then (t, .cont, s.changed)
      else
        let act := (ruled s).getD s.said
        let undone := (s.changed && !(act == .finish || act == .clarify)) ||
          ((act == .repair || act == .abstain) && s.done)
        ({ t with wrote := t.wrote || (s.changed && !undone) }, act, undone)

/-! ## A whole part, with the store -/

/-- The records, as the list of saves in them, and how many moves were run. -/
structure World where
  t : Tally
  store : List Nat
  runs : Nat
  ended : Option Act

def isEnd : Act → Bool
  | .finish | .clarify | .abstain => true
  | _ => false

/-- One move: whether it may write, what it saves, and what it reports. -/
structure Turn where
  owns : Bool
  save : Nat
  seen : Seen

def one (several : Bool) (w : World) (m : Turn) : World :=
  if w.ended.isSome then w
  else if mayRun w.t m.owns several then
    let r := settle w.t m.seen
    { t := r.1
      store := if m.seen.changed && !r.2.2 then m.save :: w.store else w.store
      runs := w.runs + 1
      ended := if isEnd r.2.1 then some r.2.1 else none }
  else w

def round (several : Bool) (w : World) (ms : List Turn) : World :=
  ms.foldl (one several) { w with t := { w.t with rounds := w.t.rounds + 1 } }

/-- The rounds, given as an endless supply of what the organs will do. -/
def go (several : Bool) (organs : Nat → List Turn) : Nat → World → World
  | 0, w => w
  | fuel + 1, w =>
    if w.ended.isSome then w
    else if mayRound w.t then go several organs fuel (round several w (organs w.t.rounds)) else w

def start (moves : Nat) (store : List Nat) : World :=
  ⟨⟨moves, 0, false, false⟩, store, 0, none⟩

/-! ## The move cap -/

theorem settle_moves (t : Tally) (s : Seen) : (settle t s).1.moves ≤ t.moves + 1 := by
  unfold settle
  repeat' split
  all_goals simp_all

theorem settle_rounds (t : Tally) (s : Seen) : (settle t s).1.rounds = t.rounds := by
  unfold settle
  repeat' split
  all_goals simp_all

theorem one_moves (several : Bool) (w : World) (m : Turn) (h : w.t.moves ≤ maxMoves) :
    (one several w m).t.moves ≤ maxMoves := by
  unfold one
  split
  · exact h
  · split
    · rename_i hr
      have h1 : w.t.moves < maxMoves := by
        unfold mayRun at hr
        simp at hr
        exact hr.1
      have h2 := settle_moves w.t m.seen
      simp only
      omega
    · exact h

theorem fold_moves (several : Bool) (ms : List Turn) :
    ∀ w : World, w.t.moves ≤ maxMoves → (ms.foldl (one several) w).t.moves ≤ maxMoves := by
  induction ms with
  | nil => intro w h; exact h
  | cons m ms ih => intro w h; exact ih _ (one_moves several w m h)

/-- **The cap.** Whatever the organs do, no more than `maxMoves` results are taken. -/
theorem moves_capped (several : Bool) (organs : Nat → List Turn) :
    ∀ (fuel : Nat) (w : World), w.t.moves ≤ maxMoves →
      (go several organs fuel w).t.moves ≤ maxMoves := by
  intro fuel
  induction fuel with
  | zero => intro w h; exact h
  | succ n ih =>
    intro w h
    unfold go
    split
    · exact h
    · split
      · exact ih _ (fold_moves several _ _ h)
      · exact h

/-! ## It always stops -/

theorem one_rounds (several : Bool) (w : World) (m : Turn) :
    (one several w m).t.rounds = w.t.rounds := by
  unfold one
  repeat' split
  · rfl
  · exact settle_rounds _ _
  · rfl

theorem fold_rounds (several : Bool) (ms : List Turn) :
    ∀ w : World, (ms.foldl (one several) w).t.rounds = w.t.rounds := by
  induction ms with
  | nil => intro w; rfl
  | cons m ms ih => intro w; rw [List.foldl_cons, ih, one_rounds]

theorem round_rounds (several : Bool) (w : World) (ms : List Turn) :
    (round several w ms).t.rounds = w.t.rounds + 1 := by
  unfold round
  rw [fold_rounds]

/-- **It stops.** After `maxRounds` rounds nothing further happens, however many are allowed:
the answer with any larger supply of rounds is the same. No organ can keep the loop going. -/
theorem always_stops (several : Bool) (organs : Nat → List Turn) :
    ∀ (fuel : Nat) (w : World), maxRounds ≤ w.t.rounds + fuel → ∀ extra : Nat,
      go several organs (fuel + extra) w = go several organs fuel w := by
  intro fuel
  induction fuel with
  | zero =>
    intro w h extra
    cases extra with
    | zero => rfl
    | succ n =>
      have hn : ¬ w.t.rounds < maxRounds := by omega
      simp [go, mayRound, hn]
  | succ n ih =>
    intro w h extra
    have e : n + 1 + extra = (n + extra) + 1 := by omega
    rw [e]
    unfold go
    split
    · rfl
    · split
      · apply ih
        rw [round_rounds]
        omega
      · rfl

theorem one_runs (several : Bool) (w : World) (m : Turn) :
    (one several w m).runs ≤ w.runs + 1 := by
  unfold one
  repeat' split
  all_goals simp

theorem fold_runs (several : Bool) (ms : List Turn) :
    ∀ w : World, (ms.foldl (one several) w).runs ≤ w.runs + ms.length := by
  induction ms with
  | nil => intro w; exact Nat.le_refl _
  | cons m ms ih =>
    intro w
    have h1 := ih (one several w m)
    have h2 := one_runs several w m
    simp only [List.foldl_cons, List.length_cons]
    omega

/-- **How much work.** With `n` organs, no more than `rounds × n` organ calls. -/
theorem runs_bounded (several : Bool) (organs : Nat → List Turn) (n : Nat)
    (hn : ∀ r, (organs r).length ≤ n) :
    ∀ (fuel : Nat) (w : World), (go several organs fuel w).runs ≤ w.runs + fuel * n := by
  intro fuel
  induction fuel with
  | zero => intro w; simp [go]
  | succ k ih =>
    intro w
    have e : (k + 1) * n = k * n + n := Nat.succ_mul k n
    unfold go
    split
    · omega
    · split
      · have h1 := ih (round several w (organs w.t.rounds))
        have h2 := fold_runs several (organs w.t.rounds)
          { w with t := { w.t with rounds := w.t.rounds + 1 } }
        have h3 := hn w.t.rounds
        have h4 : (round several w (organs w.t.rounds)).runs ≤ w.runs + (organs w.t.rounds).length := h2
        omega
      · omega

/-! ## One save -/

/-- A kept save marks the part as written, and only when nothing was written before. -/
theorem kept_once (t : Tally) (s : Seen) (hc : s.changed = true) (hk : (settle t s).2.2 = false) :
    t.wrote = false ∧ (settle t s).1.wrote = true := by
  unfold settle at hk ⊢
  generalize (ruled s).getD s.said = act at hk ⊢
  cases act <;> repeat' split at hk
  all_goals simp_all

theorem wrote_stays (t : Tally) (s : Seen) (h : t.wrote = true) : (settle t s).1.wrote = true := by
  unfold settle
  repeat' split
  all_goals simp_all

/-- What holds of the store at every moment: at most one save more than at the start, and none
unless the part is marked as written. -/
def Kept (base : List Nat) (w : World) : Prop :=
  (w.t.wrote = false → w.store = base) ∧ (w.store = base ∨ ∃ x, w.store = x :: base)

theorem one_kept (base : List Nat) (several : Bool) (w : World) (m : Turn) (h : Kept base w) :
    Kept base (one several w m) := by
  unfold one
  split
  · exact h
  · split
    · by_cases hs : m.seen.changed = true ∧ (settle w.t m.seen).2.2 = false
      · have k := kept_once w.t m.seen hs.1 hs.2
        have hb := h.1 k.1
        constructor
        · intro hw
          simp only at hw
          rw [k.2] at hw
          exact absurd hw (by decide)
        · right
          exact ⟨m.save, by simp [hs.1, hs.2, hb]⟩
      · have hf : (m.seen.changed && !(settle w.t m.seen).2.2) = false := by
          cases h1 : m.seen.changed <;> cases h2 : (settle w.t m.seen).2.2 <;> simp_all
        constructor
        · intro hw
          simp only [hf]
          apply h.1
          cases ht : w.t.wrote with
          | false => rfl
          | true =>
            have := wrote_stays w.t m.seen ht
            simp only at hw
            rw [this] at hw
            exact absurd hw (by decide)
        · simp only [hf]
          exact h.2
    · exact h

theorem fold_kept (base : List Nat) (several : Bool) (ms : List Turn) :
    ∀ w : World, Kept base w → Kept base (ms.foldl (one several) w) := by
  induction ms with
  | nil => intro w h; exact h
  | cons m ms ih => intro w h; exact ih _ (one_kept base several w m h)

/-- **One save.** For one part of a request, whatever the organs report and in whatever order,
the records end as they were or with exactly one save more. -/
theorem at_most_one_save (base : List Nat) (several : Bool) (organs : Nat → List Turn) :
    ∀ (fuel : Nat) (w : World), Kept base w → Kept base (go several organs fuel w) := by
  intro fuel
  induction fuel with
  | zero => intro w h; exact h
  | succ n ih =>
    intro w h
    unfold go
    split
    · exact h
    · split
      · exact ih _ (fold_kept base several _ _ h)
      · exact h

theorem at_most_one_save_from_start (base : List Nat) (moves : Nat) (several : Bool)
    (organs : Nat → List Turn) (fuel : Nat) :
    let w := go several organs fuel (start moves base)
    w.store = base ∨ ∃ x, w.store = x :: base :=
  (at_most_one_save base several organs fuel _ ⟨fun _ => rfl, Or.inl rfl⟩).2

/-! ### Several attempts at one part

The loop may go at a part more than once: each thing a "that" could mean, then the words
themselves, then the question inside it. An attempt that is not sent may be dropped with all it
kept; otherwise its save still counts. -/

def attempt (several : Bool) (fuel : Nat) (base : List Nat) (w : World)
    (a : (Nat → List Turn) × Bool) : World :=
  if a.2 then { w with t := ⟨w.t.moves, 0, false, false⟩, store := base, ended := none }
  else go several a.1 fuel { w with t := { w.t with rounds := 0, claimed := false }, ended := none }

/-- **One save, over every attempt.** However many times a part is gone at, and whichever attempts
are dropped, the records end as they were or with exactly one save more. -/
theorem one_save_over_attempts (base : List Nat) (several : Bool) (fuel : Nat)
    (as : List ((Nat → List Turn) × Bool)) :
    ∀ w : World, Kept base w → Kept base (as.foldl (attempt several fuel base) w) := by
  induction as with
  | nil => intro w h; exact h
  | cons a as ih =>
    intro w h
    apply ih
    unfold attempt
    split
    · exact ⟨fun _ => rfl, Or.inl rfl⟩
    · exact at_most_one_save base several a.1 fuel _ h

/-- **What is kept is what ends the part.** A save stays only with a result that finishes the part
or asks about it: never one the loop went past without a word. -/
theorem kept_save_ends (t : Tally) (s : Seen) (hc : s.changed = true)
    (hk : (settle t s).2.2 = false) : isEnd (settle t s).2.1 = true := by
  unfold settle at hk ⊢
  generalize (ruled s).getD s.said = act at hk ⊢
  cases act <;> repeat' split at hk
  all_goals simp_all [isEnd]

/-! ## What is taken back, and who may end a turn -/

/-- A result that left out something the user said is always taken back. -/
theorem left_out_is_undone (t : Tally) (s : Seen) (h : s.lacks = true) (hp : s.passed = false) :
    (settle t s).2 = (Act.repair, true) := by
  simp [settle, h, hp]

/-- An organ that says "not mine" keeps nothing it saved. -/
theorem pass_keeps_nothing (t : Tally) (s : Seen) (h : s.passed = true) (hc : s.changed = true) :
    (settle t s).2.2 = true := by
  simp [settle, h, hc]

/-- A refused or unfinished try never ends the turn and never leaves a save behind. -/
theorem unfinished_goes_on (t : Tally) (s : Seen) (hp : s.passed = false) (hl : s.lacks = false)
    (h : s.quiet = true ∨ s.more = true) :
    isEnd (settle t s).2.1 = false ∧ (s.changed = true → (settle t s).2.2 = true) := by
  unfold settle
  repeat' split
  all_goals simp_all [isEnd]

/-- The head cannot finish on a result that is not one: with nothing done and no writer, the
loop goes on, whatever the head says. -/
theorem no_finish_on_a_miss (t : Tally) (s : Seen) (hd : s.done = false) (ha : s.asks = false)
    (ho : s.owns = false) : (settle t s).2.1 ≠ Act.finish := by
  unfold settle
  repeat' split
  all_goals (try simp_all [ruled])
  all_goals (repeat' split)
  all_goals simp_all

/-- A writer never runs once the request was taken, in a later round, or inside a chain. -/
theorem writer_only_first (t : Tally) (several : Bool)
    (h : t.claimed = true ∨ several = true ∨ 1 < t.rounds ∨ t.wrote = true) :
    mayRun t true several = false := by
  unfold mayRun
  rcases h with h | h | h | h <;> simp [h]

end RebarLoop

/-! ## Reading random turns, for the Python twin -/

open RebarLoop in
def readAct : String → Act
  | "finish" => .finish | "repair" => .repair | "abstain" => .abstain | "clarify" => .clarify | _ => .cont

open RebarLoop in
def showAct : Act → String
  | .pass => "pass" | .repair => "repair" | .same => "same" | .cont => "continue"
  | .finish => "finish" | .clarify => "clarify" | .abstain => "abstain"

/-- Each line: moves rounds claimed wrote | owns several | eleven facts | the head's word. -/
partial def main : IO Unit := do
  let line ← (← IO.getStdin).getLine
  if line.isEmpty then return
  match line.trimAscii.toString.splitOn " " with
  | [m, r, c, w, own, sev, p, ch, l, ag, q, mo, po, d, a, wa, ow, said] =>
    let b := fun (x : String) => x == "1"
    let t : RebarLoop.Tally := ⟨m.toNat!, r.toNat!, b c, b w⟩
    let s : RebarLoop.Seen := ⟨b p, b ch, b l, b ag, b q, b mo, b po, b d, b a, b wa, b ow, readAct said⟩
    let (t', act, u) := RebarLoop.settle t s
    IO.println s!"{RebarLoop.mayRound t} {RebarLoop.mayRun t (b own) (b sev)} {t'.moves} {t'.rounds} {t'.claimed} {t'.wrote} {showAct act} {u}"
  | _ => throw (IO.userError s!"bad line: {line}")
  main
