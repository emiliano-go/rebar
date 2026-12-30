/-!
# Nothing is said that cannot be traced

Lean 4, `Init` only, no `sorry`, no `axiom`.

Every organ, writer and neural head is an adversary here: the reply may be any text at all, and
the cut into pieces may come from anywhere. `valid` is what lets a reply out. The theorems hold for
every reply it accepts. The Python twin is `core_py/attest.py`;
`tests/test_attest_lean.py` runs both on the same random replies.

What this does not prove: that a source tells the truth, that a true sentence answers the
question asked, or that two true pieces next to each other mean what was intended.
-/

namespace RebarAttest

/-- Numbers are `m / 10 ^ e`. -/
structure Dec where
  m : Int
  e : Nat
  deriving DecidableEq, Repr

inductive Op where
  | add | sub | mul | div
  deriving DecidableEq, Repr

/-- A fraction with a denominator that is never zero. -/
structure Frac where
  num : Int
  den : Int
  ok : den ≠ 0

def Dec.frac (d : Dec) : Frac :=
  ⟨d.m, 10 ^ d.e, Int.pow_ne_zero (by decide)⟩

def apply2 (op : Op) (a b : Frac) : Option Frac :=
  match op with
  | .add => some ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_ne_zero a.ok b.ok⟩
  | .sub => some ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_ne_zero a.ok b.ok⟩
  | .mul => some ⟨a.num * b.num, a.den * b.den, Int.mul_ne_zero a.ok b.ok⟩
  | .div => if h : b.num ≠ 0 then some ⟨a.num * b.den, a.den * b.num, Int.mul_ne_zero a.ok h⟩ else none

/-- `|2 (x · 10^e - m)| ≤ 1`, without dividing: `shown` is `x` to the last place shown. -/
def rounds (x : Frac) (shown : Dec) : Bool :=
  decide ((2 * (x.num * 10 ^ shown.e - shown.m * x.den)).natAbs ≤ x.den.natAbs)

def digits (cs : List Char) : Nat := cs.foldl (fun n c => n * 10 + (c.toNat - 48)) 0

/-- `1,200.50` is `120050 / 10 ^ 2`. The number is read off the text itself. -/
def parse (s : List Char) : Option Dec :=
  let t := s.filter (· != ',')
  let whole := t.takeWhile (· != '.')
  let rest := t.dropWhile (· != '.')
  let part := rest.drop 1
  if whole.isEmpty || !whole.all Char.isDigit || !part.all Char.isDigit ||
      (!rest.isEmpty && part.isEmpty) then none
  else some ⟨digits (whole ++ part), part.length⟩

def asOp : List Char → Option Op
  | ['+'] => some .add
  | ['-'] => some .sub
  | ['*'] => some .mul
  | ['/'] => some .div
  | _ => none

/-- The steps, in reverse Polish order, over a stack of exact fractions. -/
def run : List (List Char) → List Frac → Option Frac
  | [], [x] => some x
  | [], _ => none
  | t :: ts, st => match asOp t with
    | some op => match st with
      | b :: a :: rest => match apply2 op a b with
        | some x => run ts (x :: rest)
        | none => none
      | _ => none
    | none => match parse t with
      | some d => run ts (d.frac :: st)
      | none => none

/-! ## The pieces -/

structure Source where
  own : Bool                -- the user's own words
  row : Nat                 -- the record it is a field of; 0 when it is not one
  text : List Char

structure Sum where
  count : Bool              -- how many parts there are, rather than what they come to
  parts : List (List Char)
  shown : List Char

inductive Piece where
  | glue (text : List Char)
  | fixed (i : Nat)
  | read (i start len : Nat) (raised : Bool)
  | worked (i : Nat)
  deriving Repr

structure Book where
  wording : List (List Char)
  sources : List Source
  sums : List Sum

/-- The sum, done again from the text of its parts, comes to the text shown. -/
def Sum.right (s : Sum) : Bool :=
  match parse s.shown with
  | some v => if s.count then decide (v = ⟨s.parts.length, 0⟩) else
    match run s.parts [] with
    | some x => rounds x v
    | none => false
  | none => false

def isGlue (c : Char) : Bool :=
  " \n\t.,:;!?—–-…\"'“”‘’()[]*`_|/#•=+<>×÷".toList.contains c

/-- Letters and digits: ASCII ones, and everything above ASCII that is not glue. -/
def inWord (c : Char) : Bool := c.isAlphanum || (decide (127 < c.toNat) && !isGlue c)

def slice (s : List Char) (start len : Nat) : List Char := (s.drop start).take len

/-- `at` is not in the middle of a word. -/
def edge (s : List Char) (at_ : Nat) : Bool :=
  match at_ with
  | 0 => true
  | k + 1 => match s[k]?, s[k + 1]? with
    | some a, some b => !(inWord a && inWord b)
    | _, _ => true

def row (s : List Char) : Nat := (s.filter (· == ' ')).length + 1
def minRow : Nat := 4

/-- `part` stands in `s`, at whole-word edges. -/
def holds (s part : List Char) : Bool :=
  (List.range (s.length + 1)).any fun k =>
    slice s k part.length == part && decide (k + part.length ≤ s.length) &&
      edge s k && edge s (k + part.length)

def accounted (b : Book) (part : List Char) : Bool :=
  !part.isEmpty && b.sources.any (fun s => holds s.text part)

/-- The same words with the first letter made a capital. -/
def raise : List Char → List Char
  | [] => []
  | c :: cs => c.toUpper :: cs

/-- The text of a piece, when the piece holds up. -/
def textOf (b : Book) : Piece → Option (List Char)
  | .glue t => if t.all isGlue then some t else none
  | .fixed i => b.wording[i]?
  | .read i start len up => match b.sources[i]? with
    | some s =>
      if decide (0 < len) && decide (start + len ≤ s.text.length) && edge s.text start &&
          edge s.text (start + len) &&
          (s.own || decide (len = s.text.length) || decide (minRow ≤ row (slice s.text start len)))
      then some (if up then raise (slice s.text start len) else slice s.text start len) else none
    | none => none
  | .worked i => match b.sums[i]? with
    | some s => if s.right && s.parts.all (fun p => (asOp p).isSome || accounted b p) then some s.shown else none
    | none => none

def render (b : Book) : List Piece → Option (List Char)
  | [] => some []
  | p :: ps => match textOf b p, render b ps with
    | some t, some rest => some (t ++ rest)
    | _, _ => none

/-- Marks that end nothing: a space, an apostrophe, a hyphen, emphasis. -/
def joins (c : Char) : Bool := " '’`*_-".toList.contains c

/-- A stretch out of a longer text, not all of it. -/
def isPart (b : Book) (i start len : Nat) : Bool :=
  match b.sources[i]? with
  | some s => !(decide (start = 0) && decide (len = s.text.length))
  | none => true

/-- No two parts of what was read stand side by side with nothing that ends the first. `after`
says whether one has just ended. -/
def unstitched (b : Book) : Bool → List Piece → Bool
  | _, [] => true
  | after, .read i s n _ :: ps =>
    if isPart b i s n then !after && unstitched b true ps else unstitched b after ps
  | after, .glue t :: ps => unstitched b (after && t.all joins) ps
  | _, .fixed _ :: ps => unstitched b false ps
  | _, .worked _ :: ps => unstitched b false ps

/-- Marks that end a sentence, a line or a cell. -/
def parts (c : Char) : Bool := ".;!?\n|".toList.contains c

def rowOf (b : Book) (i : Nat) : Nat := match b.sources[i]? with
  | some s => s.row
  | none => 0

/-- Fields side by side are fields of one record. `last` is the record being told. -/
def bound (b : Book) : Nat → List Piece → Bool
  | _, [] => true
  | last, .read i _ _ _ :: ps =>
    (rowOf b i == 0 || last == 0 || rowOf b i == last) &&
      bound b (if rowOf b i == 0 then last else rowOf b i) ps
  | last, .glue t :: ps => bound b (if t.any parts then 0 else last) ps
  | _, .fixed _ :: ps => bound b 0 ps
  | _, .worked _ :: ps => bound b 0 ps

/-- What lets a reply out. -/
def valid (b : Book) (ps : List Piece) (reply : List Char) : Bool :=
  render b ps == some reply && unstitched b false ps && bound b 0 ps

theorem bound_tail (b : Book) (pre ps : List Piece) (last : Nat)
    (h : bound b last (pre ++ ps) = true) : ∃ last', bound b last' ps = true := by
  induction pre generalizing last with
  | nil => exact ⟨last, h⟩
  | cons p pre ih =>
    cases p with
    | read i s n u =>
      simp only [List.cons_append, bound, Bool.and_eq_true] at h
      exact ih _ h.2
    | glue t => exact ih _ h
    | fixed i => exact ih _ h
    | worked i => exact ih _ h

theorem bound_glue (b : Book) (gs : List (List Char)) (h : ∀ g ∈ gs, g.any parts = false)
    (ps : List Piece) (last : Nat) : bound b last (gs.map Piece.glue ++ ps) = bound b last ps := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.map_cons, List.cons_append, bound, h g List.mem_cons_self]
    exact ih (fun x hx => h x (List.mem_cons_of_mem _ hx))

/-- **No mixing of records.** A field of one record never stands next to a field of another with
nothing between them that ends the first: "fuel, 14" is not said when 14 belongs to lunch. -/
theorem records_not_mixed (b : Book) (pre post : List Piece) (gs : List (List Char)) (reply : List Char)
    (i s n j s' n' : Nat) (u u' : Bool) (hg : ∀ g ∈ gs, g.any parts = false)
    (h1 : rowOf b i ≠ 0) (h2 : rowOf b j ≠ 0) (hne : rowOf b j ≠ rowOf b i) :
    valid b (pre ++ .read i s n u :: (gs.map Piece.glue ++ .read j s' n' u' :: post)) reply = false := by
  cases hv : valid b (pre ++ .read i s n u :: (gs.map Piece.glue ++ .read j s' n' u' :: post)) reply with
  | false => rfl
  | true =>
    simp only [valid, Bool.and_eq_true] at hv
    obtain ⟨last, h⟩ := bound_tail b pre _ 0 hv.2
    simp only [bound, Bool.and_eq_true] at h
    have h := h.2
    rw [bound_glue b gs hg] at h
    simp [bound, h1, h2, hne] at h

theorem joins_keep (b : Book) (gs : List (List Char)) (h : ∀ g ∈ gs, g.all joins = true)
    (ps : List Piece) : unstitched b true (gs.map Piece.glue ++ ps) = unstitched b true ps := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.map_cons, List.cons_append, unstitched, h g List.mem_cons_self, Bool.and_self]
    exact ih (fun x hx => h x (List.mem_cons_of_mem _ hx))

theorem unstitched_tail (b : Book) (pre ps : List Piece) (after : Bool)
    (h : unstitched b after (pre ++ ps) = true) : ∃ after', unstitched b after' ps = true := by
  induction pre generalizing after with
  | nil => exact ⟨after, h⟩
  | cons p pre ih =>
    cases p with
    | read i s n u =>
      simp only [List.cons_append, unstitched] at h
      split at h
      · rw [Bool.and_eq_true] at h
        exact ih _ h.2
      · exact ih _ h
    | glue t => exact ih _ h
    | fixed i => exact ih _ h
    | worked i => exact ih _ h

/-- **Nothing stitched.** A reply that is let out never puts two parts of longer texts next to
each other with nothing that ends the first, so a word cannot be left out of the middle of a
sentence without a mark there. -/
theorem nothing_stitched (b : Book) (pre post : List Piece) (gs : List (List Char)) (reply : List Char)
    (i s n j s' n' : Nat) (u u' : Bool) (hg : ∀ g ∈ gs, g.all joins = true)
    (h1 : isPart b i s n = true) (h2 : isPart b j s' n' = true) :
    valid b (pre ++ .read i s n u :: (gs.map Piece.glue ++ .read j s' n' u' :: post)) reply = false := by
  cases hv : valid b (pre ++ .read i s n u :: (gs.map Piece.glue ++ .read j s' n' u' :: post)) reply with
  | false => rfl
  | true =>
    simp only [valid, Bool.and_eq_true] at hv
    obtain ⟨after, h⟩ := unstitched_tail b pre _ false hv.1.2
    simp only [unstitched, h1, ite_true, Bool.and_eq_true] at h
    rw [joins_keep b gs hg] at h
    simp [unstitched, h2] at h

/-! ## What an accepted piece is -/

/-- Where a stretch of a reply comes from. -/
inductive Traced (b : Book) (t : List Char) : Prop where
  | glue (h : ∀ c ∈ t, isGlue c = true)
  | fixed (h : t ∈ b.wording)
  | read (s : Source) (hs : s ∈ b.sources) (before said after : List Char)
      (h : s.text = before ++ said ++ after) (same : t = said ∨ t = raise said)
      (long : s.own = true ∨ said = s.text ∨ minRow ≤ row said)
  | worked (s : Sum) (hs : s ∈ b.sums) (h : t = s.shown)
      (sum : s.right = true)
      (from_ : ∀ p ∈ s.parts, ((asOp p).isSome || accounted b p) = true)

theorem slice_split (s : List Char) (start len : Nat) :
    s = s.take start ++ slice s start len ++ (s.drop start).drop len := by
  unfold slice
  rw [List.append_assoc, List.take_append_drop, List.take_append_drop]

theorem piece_traced (b : Book) (p : Piece) (t : List Char) (h : textOf b p = some t) :
    Traced b t := by
  cases p with
  | glue g =>
    simp only [textOf] at h
    split at h
    · rename_i hg
      cases h
      exact .glue (fun c hc => List.all_eq_true.mp hg c hc)
    · cases h
  | fixed i =>
    simp only [textOf] at h
    exact .fixed (List.mem_of_getElem? h)
  | read i start len up =>
    simp only [textOf] at h
    split at h
    · rename_i s hs
      split at h
      · rename_i hc
        cases h
        refine .read s (List.mem_of_getElem? hs) _ _ _ (slice_split s.text start len)
          (by cases up <;> simp) ?_
        simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hc
        obtain ⟨⟨⟨⟨_, hle⟩, _⟩, _⟩, hl⟩ := hc
        rcases hl with (hl | hl) | hl
        · exact .inl hl
        · right; left
          have h0 : start = 0 := by omega
          subst h0
          unfold slice
          rw [List.drop_zero, hl, List.take_length]
        · exact .inr (.inr hl)
      · cases h
    · cases h
  | worked i =>
    simp only [textOf] at h
    split at h
    · rename_i s hs
      split at h
      · rename_i hc
        cases h
        rw [Bool.and_eq_true] at hc
        exact .worked s (List.mem_of_getElem? hs) rfl hc.1 (fun p hp => List.all_eq_true.mp hc.2 p hp)
      · cases h
    · cases h

/-- **Nothing invented.** A reply that is let out is, from its first character to its last, a row
of pieces each of which is traced: punctuation, the program's fixed wording, words read this turn
in a row, or a number worked out from numbers that were read. -/
theorem reply_traced (b : Book) (ps : List Piece) (reply : List Char)
    (h : valid b ps reply = true) :
    ∃ texts : List (List Char), reply = texts.flatten ∧ ∀ t ∈ texts, Traced b t := by
  replace h : render b ps = some reply := by
    simp only [valid, Bool.and_eq_true] at h
    simpa using h.1.1
  induction ps generalizing reply with
  | nil =>
    simp only [render] at h
    cases h
    exact ⟨[], rfl, fun t ht => by cases ht⟩
  | cons p ps ih =>
    simp only [render] at h
    split at h
    · rename_i t rest ht hrest
      cases h
      obtain ⟨texts, he, hall⟩ := ih rest hrest
      refine ⟨t :: texts, by rw [he]; rfl, ?_⟩
      intro x hx
      cases hx with
      | head => exact piece_traced b p t ht
      | tail _ hx => exact hall x hx
    · cases h

theorem upper_not_digit (a : Char) (h : 'a'.val ≤ a.val ∧ a.val ≤ 'z'.val) :
    a.toUpper.isDigit = false := by
  have h1 : 97 ≤ a.val.toNat := UInt32.le_iff_toNat_le.mp h.1
  have h2 : a.val.toNat ≤ 122 := UInt32.le_iff_toNat_le.mp h.2
  have : a = Char.ofNat a.val.toNat := by simp [Char.ofNat_toNat]
  rw [this]
  generalize a.val.toNat = n at h1 h2
  have : ∀ n : Fin 123, 97 ≤ n.val → (Char.ofNat n.val).toUpper.isDigit = false := by decide
  exact this ⟨n, by omega⟩ h1

theorem digit_of_raise (said : List Char) (c : Char) (h : c ∈ raise said) (hd : c.isDigit = true) :
    c ∈ said := by
  cases said with
  | nil => simp [raise] at h
  | cons a as =>
    simp only [raise, List.mem_cons] at h
    rcases h with h | h
    · subst h
      by_cases hl : 'a'.val ≤ a.val ∧ a.val ≤ 'z'.val
      · exfalso
        revert hd
        have := upper_not_digit a hl
        simp [this]
      · have : a.toUpper = a := by
          unfold Char.toUpper
          split
          · rename_i hx
            exact absurd hx hl
          · rfl
        rw [this]
        exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ h

/-- **No invented numbers.** Every digit of a reply stands in something that was read, in a sum
that was done again, or in the program's own fixed wording (its examples; the Python test lists
every wording that holds a digit). -/
theorem digits_traced (b : Book) (ps : List Piece) (reply : List Char)
    (h : valid b ps reply = true) (gl : ∀ c, isGlue c = true → c.isDigit = false)
    (c : Char) (hc : c ∈ reply) (hd : c.isDigit = true) :
    (∃ s ∈ b.sources, c ∈ s.text) ∨
      (∃ s ∈ b.sums, c ∈ s.shown ∧ s.right = true) ∨ (∃ w ∈ b.wording, c ∈ w) := by
  obtain ⟨texts, he, hall⟩ := reply_traced b ps reply h
  rw [he] at hc
  obtain ⟨t, ht, hct⟩ := List.mem_flatten.mp hc
  cases hall t ht with
  | glue hg => have := gl c (hg c hct); simp [hd] at this
  | fixed hw => exact .inr (.inr ⟨t, hw, hct⟩)
  | read s hs before said after hsplit same _ =>
    left
    refine ⟨s, hs, ?_⟩
    have hin : c ∈ said := by
      rcases same with same | same
      · exact same ▸ hct
      · exact digit_of_raise said c (same ▸ hct) hd
    rw [hsplit]
    simp [hin]
  | worked s hs hshown hsum _ => exact .inr (.inl ⟨s, hs, hshown ▸ hct, hsum⟩)

/-- Punctuation holds no digit, so the condition above always holds. -/
theorem glue_no_digit (c : Char) (h : isGlue c = true) : c.isDigit = false := by
  simp only [isGlue, List.contains_iff_mem] at h
  revert h c
  decide

/-- With nothing read and nothing worked out, a reply can only be the program's own wording. -/
theorem nothing_read_nothing_claimed (b : Book) (hs : b.sources = []) (hm : b.sums = [])
    (ps : List Piece) (reply : List Char) (h : valid b ps reply = true) :
    ∃ texts : List (List Char), reply = texts.flatten ∧
      ∀ t ∈ texts, (∀ c ∈ t, isGlue c = true) ∨ t ∈ b.wording := by
  obtain ⟨texts, he, hall⟩ := reply_traced b ps reply h
  refine ⟨texts, he, fun t ht => ?_⟩
  cases hall t ht with
  | glue hg => exact .inl hg
  | fixed hw => exact .inr hw
  | read s hmem => rw [hs] at hmem; cases hmem
  | worked s hmem => rw [hm] at hmem; cases hmem

/-- Counting is exact: a count that is accepted is the number of things counted. -/
theorem count_exact (ps : List (List Char)) (shown : List Char)
    (h : (Sum.mk true ps shown).right = true) : parse shown = some ⟨ps.length, 0⟩ := by
  unfold Sum.right at h
  split at h <;> simp_all

end RebarAttest

/-! ## Reading random replies, for the Python twin -/

open RebarAttest

def chars (h : String) : List Char :=      -- code points, joined by '.', or '-' for nothing
  if h == "-" then [] else (h.splitOn ".").map fun n => Char.ofNat n.toNat!

def readPiece (x : String) : Piece :=
  match x.splitOn ":" with
  | ["g", t] => .glue (chars t)
  | ["f", i] => .fixed i.toNat!
  | ["r", i, a, n] => .read i.toNat! a.toNat! n.toNat! false
  | ["R", i, a, n] => .read i.toNat! a.toNat! n.toNat! true
  | ["w", i] => .worked i.toNat!
  | _ => .fixed 999999

def fields (x : String) : List String := if x == "" then [] else x.splitOn ","

/-- Each line: wording | sources | sums | pieces | reply. -/
partial def main : IO Unit := do
  let line ← (← IO.getStdin).getLine
  if line.isEmpty then return
  match line.trimAscii.toString.splitOn "|" with
  | [w, src, sums, ps, reply] =>
    let b : Book := {
      wording := (fields w).map chars
      sources := (fields src).map fun x => match x.splitOn ":" with
        | [o, r, t] => ⟨o == "1", r.toNat!, chars t⟩
        | _ => ⟨false, 0, []⟩
      sums := (fields sums).map fun x => match x.splitOn ":" with
        | [op, parts, shown] => ⟨op == "count", (if parts == "" then [] else parts.splitOn "/").map chars, chars shown⟩
        | _ => ⟨true, [], []⟩ }
    IO.println (valid b ((fields ps).map readPiece) (chars reply))
  | _ => throw (IO.userError s!"bad line: {line}")
  main
