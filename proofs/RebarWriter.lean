/-!
# The graph-bound writer's scope, provenance, and append-only invariants

Lean 4, `Init` only, no `sorry`, no `axiom`.

The decoder and Graph-JEPA encoder are treated as adversaries: they may propose any token ID,
fixed or graph-bound, at any step. The mask and append-only node table enforce three properties:
1. A reverted `TurnGraph` node can never be emitted.
2. Every emitted graph token points to a live node in `TurnGraph` (zero unknown names/citations).
3. Appending a new commit node preserves all earlier node indices (KV-cache prefix stays valid).

The Python twin is `organ/graph/jepa_writer.py`.
-/

namespace RebarWriter

structure Node where
  id : Nat
  live : Bool
  deriving DecidableEq, Repr

/-- A token is either a fixed-vocab ID (`< vFixed`) or a graph node index (`>= vFixed`). -/
def isGraphTok (vFixed tok : Nat) : Bool :=
  decide (vFixed <= tok)

def nodeIndex (vFixed tok : Nat) : Nat :=
  tok - vFixed

/-- Whether `tok` is permitted by the live-node scope mask of `nodes`. -/
def allowed (vFixed : Nat) (nodes : List Node) (tok : Nat) : Bool :=
  if tok < vFixed then
    true
  else
    match nodes[tok - vFixed]? with
    | some n => n.live
    | none => false

/-- 1. No reverted (`live = false`) node can ever pass the scope mask. -/
theorem reverted_never_allowed (vFixed tok : Nat) (nodes : List Node) (n : Node)
    (hge : vFixed <= tok)
    (hget : nodes[tok - vFixed]? = some n)
    (hdead : n.live = false) :
    allowed vFixed nodes tok = false := by
  unfold allowed
  have hnotlt : ¬ (tok < vFixed) := Nat.not_lt.mpr hge
  simp [hnotlt, hget, hdead]

/-- 2. Any allowed graph token resolves to an existing live node in `TurnGraph`. -/
theorem allowed_graph_tok_is_live (vFixed tok : Nat) (nodes : List Node)
    (hge : vFixed <= tok)
    (hok : allowed vFixed nodes tok = true) :
    ∃ n, nodes[tok - vFixed]? = some n ∧ n.live = true := by
  unfold allowed at hok
  have hnotlt : ¬ (tok < vFixed) := Nat.not_lt.mpr hge
  simp [hnotlt] at hok
  cases h : nodes[tok - vFixed]? with
  | none => simp [h] at hok
  | some n =>
    simp [h] at hok
    exact ⟨n, rfl, hok⟩

/-- 3. Appending a new node to `TurnGraph` preserves every earlier node index. -/
theorem append_preserves_prefix (nodes : List Node) (newNode : Node) (i : Nat)
    (hlt : i < nodes.length) :
    (nodes ++ [newNode])[i]? = nodes[i]? := by
  simp [List.getElem?_append_left hlt]

end RebarWriter
