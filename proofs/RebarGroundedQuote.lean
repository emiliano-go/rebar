/-!
# A reply that cannot invent

Lean 4, `Init` only, no `sorry`, no `axiom`.

The model never writes. It names entries of a list of candidate spans, and code writes the
reply. The model and the sentence splitter are both treated as adversaries: they may return
any numbers. A checker decides which spans are shown, and the theorem is about what is shown.

Proved: every line of every reply is a contiguous part of the source it names, and that part
begins and ends on a sentence boundary.

NOT proved: that a quoted sentence answers the question, that the source is true, that a
sentence keeps its meaning without the ones around it, that an abbreviation is not taken for
a sentence end, or that the running Python refines these definitions
(`tests/test_grounded_quote_lean.py` compares the two checkers).
-/

namespace RebarQuote

def isEnd (c : Char) : Bool := c == '.' || c == '!' || c == '?'
def isGap (c : Char) : Bool := c == ' ' || c == '\n'

structure Span where
  src : Nat
  start : Nat
  len : Nat

def quote (s : List Char) (start len : Nat) : List Char := (s.drop start).take len

/-- The text before a quote lets a sentence begin there. -/
def startsOk (before : List Char) : Bool :=
  match before.reverse with
  | [] => true
  | c :: rest =>
    if c == '\n' then true
    else if c == ' ' then
      match rest.dropWhile (· == ' ') with
      | [] => true
      | d :: _ => isEnd d || d == '\n'
    else false

/-- The quote ends a sentence, given what follows it. -/
def endsOk (q after : List Char) : Bool :=
  match after with
  | [] => true
  | c :: _ => c == '\n' || (isGap c && (match q.reverse with | [] => false | d :: _ => isEnd d))

def accept (s : List Char) (start len : Nat) : Bool :=
  decide (0 < len) && decide (start + len ≤ s.length) &&
  startsOk (s.take start) && endsOk (quote s start len) (s.drop (start + len))

/-- What is shown for one pick: nothing, unless the checker accepts the span. -/
def line (sources : List (List Char)) (p : Span) : Option (Nat × List Char) :=
  match sources[p.src]? with
  | none => none
  | some s => if accept s p.start p.len then some (p.src, quote s p.start p.len) else none

/-- The whole reply, for any candidate list and any picks. An empty list is a refusal. -/
def reply (sources : List (List Char)) (pool : List Span) (picks : List Nat) :
    List (Nat × List Char) :=
  picks.filterMap fun i => (pool[i]?).bind (line sources)

theorem split_at (s : List Char) (start len : Nat) :
    s = s.take start ++ quote s start len ++ s.drop (start + len) := by
  unfold quote
  rw [← List.drop_drop, List.append_assoc, List.take_append_drop, List.take_append_drop]

/-- Soundness: whatever the model and the splitter return, every line shown is a whole,
contiguous, boundary-aligned part of the source it is attributed to. -/
theorem every_line_is_quoted (sources : List (List Char)) (pool : List Span)
    (picks : List Nat) (n : Nat) (text : List Char)
    (h : (n, text) ∈ reply sources pool picks) :
    ∃ s before after, sources[n]? = some s ∧ s = before ++ text ++ after ∧
      text ≠ [] ∧ startsOk before = true ∧ endsOk text after = true := by
  unfold reply at h
  obtain ⟨i, _, hi⟩ := List.mem_filterMap.mp h
  obtain ⟨p, _, hp⟩ := Option.bind_eq_some_iff.mp hi
  unfold line at hp
  split at hp
  · simp at hp
  rename_i s hs
  split at hp
  case isFalse => simp at hp
  rename_i ha
  simp only [Option.some.injEq, Prod.mk.injEq] at hp
  obtain ⟨hn, ht⟩ := hp
  unfold accept at ha
  simp only [Bool.and_eq_true, decide_eq_true_eq] at ha
  obtain ⟨⟨⟨hlen, hbound⟩, hstart⟩, hend⟩ := ha
  subst hn ht
  refine ⟨s, s.take p.start, s.drop (p.start + p.len), hs, split_at s p.start p.len,
    ?_, hstart, hend⟩
  intro hnil
  have hl : (quote s p.start p.len).length = 0 := by rw [hnil]; rfl
  unfold quote at hl
  rw [List.length_take, List.length_drop] at hl
  omega

/-- The model can only choose: it can never make a line appear that no span accounts for. -/
theorem no_picks_no_claims (sources : List (List Char)) (pool : List Span) :
    reply sources pool [] = [] := rfl

end RebarQuote

/-- For the comparison test: each input line is `start len source`, newlines written as `~`. -/
partial def main : IO Unit := do
  let rec loop (h : IO.FS.Stream) : IO Unit := do
    let row ← h.getLine
    if row.isEmpty then return
    let row := (row.splitOn "\n").headD ""
    match row.splitOn "\t" with
    | [a, b, src] =>
      let s := src.toList.map fun c => if c == '~' then '\n' else c
      IO.println (toString (RebarQuote.accept s a.toNat! b.toNat!))
    | _ => IO.println "bad"
    loop h
  loop (← IO.getStdin)
