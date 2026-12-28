/-!
# Grounding across the heads and the reply writer

Lean 4, `Init` only, no `sorry`, no `axiom`.

The writer is treated as an adversary: it may emit any token sequence. A checker decides what
is accepted, and the theorems are about accepted output only. Values never pass through the
writer: it emits slot numbers and code puts the values in.

What this does not prove: that the chosen evidence answers the question, that a sentence made
of allowed words means what was intended, or that the running Python refines these definitions
(`tests/test_reply_check_lean.py` compares the two checkers).
-/

namespace RebarReply

/-! ## Input head: a value is a slice of the request -/

/-- A span chosen by the model: any two numbers. -/
def slice (request : List Char) (start len : Nat) : List Char :=
  (request.drop start).take len

/-- Whatever numbers the model picks, the value is a contiguous part of the request. -/
theorem input_value_copied (request : List Char) (start len : Nat) :
    ∃ before after, request = before ++ slice request start len ++ after := by
  refine ⟨request.take start, (request.drop start).drop len, ?_⟩
  unfold slice
  rw [List.append_assoc, List.take_append_drop, List.take_append_drop]

/-! ## Visual head: an object answer names only detected objects -/

structure Box where
  label : String
  x0 : Int
  x1 : Int

def leftOf (a b : Box) : Bool := decide (a.x1 ≤ b.x0)

def thingsLeftOf (detected : List Box) (target : Box) : List Box :=
  detected.filter (fun a => leftOf a target)

theorem visual_answer_detected (detected : List Box) (target a : Box)
    (h : a ∈ thingsLeftOf detected target) : a ∈ detected ∧ a.x1 ≤ target.x0 := by
  unfold thingsLeftOf leftOf at h
  rw [List.mem_filter] at h
  exact ⟨h.1, of_decide_eq_true h.2⟩

/-! ## Output head and writer -/

inductive Tok where
  | word (w : String)
  | slot (i : Nat)
  deriving DecidableEq

/-- A value and the evidence source it was copied from. -/
structure Fact where
  value : List Char
  source : Nat

def Attested (sources : List (List Char)) (f : Fact) : Prop :=
  ∃ s before after, sources[f.source]? = some s ∧ s = before ++ f.value ++ after

def allowed (lexicon : List String) (slots : Nat) : Tok → Bool
  | .word w => lexicon.contains w
  | .slot i => decide (i < slots)

/-- Every token allowed, and every planned fact stated exactly once. -/
def accepts (lexicon : List String) (slots : Nat) (out : List Tok) : Bool :=
  out.all (allowed lexicon slots) &&
  (List.range slots).all (fun i => out.countP (fun t => t == Tok.slot i) == 1)

def render (facts : List Fact) : Tok → Option (List Char)
  | .word w => some w.toList
  | .slot i => (facts[i]?).map (·.value)

def reply (facts : List Fact) (out : List Tok) : List (List Char) :=
  out.filterMap (render facts)

/-- Every piece of an accepted reply is an allowed word or a planned value. -/
theorem piece_is_word_or_value (lexicon : List String) (facts : List Fact) (out : List Tok)
    (h : accepts lexicon facts.length out = true) (p : List Char) (hp : p ∈ reply facts out) :
    (∃ w, w ∈ lexicon ∧ p = w.toList) ∨ (∃ f, f ∈ facts ∧ p = f.value) := by
  unfold accepts at h
  rw [Bool.and_eq_true] at h
  have hall := List.all_eq_true.mp h.1
  unfold reply at hp
  rw [List.mem_filterMap] at hp
  obtain ⟨t, ht, hr⟩ := hp
  have hok := hall t ht
  cases t with
  | word w =>
    left
    refine ⟨w, ?_, ?_⟩
    · exact List.contains_iff_mem.mp hok
    · simp [render] at hr
      exact hr.symm
  | slot i =>
    right
    simp [render] at hr
    obtain ⟨f, hf, hv⟩ := hr
    exact ⟨f, List.mem_of_getElem? hf, hv.symm⟩

/-- If the plan's values are attested, nothing factual in the reply is invented. -/
theorem reply_grounded (lexicon : List String) (sources : List (List Char)) (facts : List Fact)
    (out : List Tok) (h : accepts lexicon facts.length out = true)
    (ha : ∀ f, f ∈ facts → Attested sources f) (p : List Char) (hp : p ∈ reply facts out) :
    (∃ w, w ∈ lexicon ∧ p = w.toList) ∨ (∃ f, f ∈ facts ∧ p = f.value ∧ Attested sources f) := by
  cases piece_is_word_or_value lexicon facts out h p hp with
  | inl hw => exact Or.inl hw
  | inr hv =>
    obtain ⟨f, hf, he⟩ := hv
    exact Or.inr ⟨f, hf, he, ha f hf⟩

/-- A writer cannot add a number: with a digit-free word list, digits come only from facts. -/
theorem digits_only_from_facts (lexicon : List String) (facts : List Fact) (out : List Tok)
    (h : accepts lexicon facts.length out = true)
    (hl : ∀ w, w ∈ lexicon → ∀ c, c ∈ w.toList → c.isDigit = false)
    (p : List Char) (hp : p ∈ reply facts out) (c : Char) (hc : c ∈ p) (hd : c.isDigit = true) :
    ∃ f, f ∈ facts ∧ p = f.value := by
  cases piece_is_word_or_value lexicon facts out h p hp with
  | inl hw =>
    obtain ⟨w, hw, he⟩ := hw
    subst he
    have := hl w hw c hc
    rw [this] at hd
    exact absurd hd (by decide)
  | inr hv => exact hv

/-- The writer cannot drop a planned fact either. -/
theorem every_fact_stated (lexicon : List String) (facts : List Fact) (out : List Tok)
    (h : accepts lexicon facts.length out = true) (i : Nat) (hi : i < facts.length) :
    Tok.slot i ∈ out := by
  unfold accepts at h
  rw [Bool.and_eq_true] at h
  have := List.all_eq_true.mp h.2 i (List.mem_range.mpr hi)
  have hc : out.countP (fun t => t == Tok.slot i) = 1 := eq_of_beq this
  have hpos : 0 < out.countP (fun t => t == Tok.slot i) := by omega
  obtain ⟨t, ht, he⟩ := List.countP_pos_iff.mp hpos
  have : t = Tok.slot i := eq_of_beq he
  exact this ▸ ht

/-! ## Changes to records -/

inductive Msg where
  | yes
  | other

/-- One turn: given what waits for a yes, what gets applied. -/
def applied {Change : Type} (waiting : Option Change) : Msg → Option Change
  | .yes => waiting
  | .other => none

theorem change_needs_yes {Change : Type} (waiting : Option Change) (m : Msg) (c : Change)
    (h : applied waiting m = some c) : m = Msg.yes ∧ waiting = some c := by
  cases m with
  | yes => exact ⟨rfl, h⟩
  | other => simp [applied] at h

/-! ## Executable checker, for comparison with the Python one -/

def parseTok (s : String) : Tok :=
  match s.toList with
  | '#' :: rest =>
    match (String.ofList rest).toNat? with
    | some i => .slot i
    | none => .word s
  | _ => .word s

/-- Input lines: the lexicon, the slot count, the output tokens. -/
def check (lexicon slots out : String) : Bool :=
  let words := (lexicon.splitOn " ").filter (· ≠ "")
  let toks := ((out.splitOn " ").filter (· ≠ "")).map parseTok
  accepts words (slots.trimAscii.toString.toNat?.getD 0) toks

end RebarReply

def main : IO Unit := do
  let stdin ← IO.getStdin
  repeat do
    let lexicon ← stdin.getLine
    if lexicon.isEmpty then break
    let slots ← stdin.getLine
    let out ← stdin.getLine
    let strip := fun (s : String) => (s.dropEndWhile (· == '\n')).toString
    IO.println (toString (RebarReply.check (strip lexicon) (strip slots) (strip out)))
