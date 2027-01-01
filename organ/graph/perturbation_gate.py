# Proven in proofs/RebarWriter.lean
"""Generic PerturbationGate: adversarial verification across Code, Math, SQL, and Claims.

Unifies mutation testing, math boundary/counterexample probing, SQL invariant
checks, and claim-twin grounding under one loop-native abstraction:
``(artifact, perturb_fn, verify_fn) -> TurnGraph miss/evidence nodes``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from organ.graph.turn_graph import TurnGraph

_LOG = logging.getLogger("rebar.perturbation_gate")


@dataclass(frozen=True)
class Perturbation:
    """One adversarial perturbation of an artifact."""

    perturbation_id: str
    domain: str
    description: str
    mutated: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PerturbationReport:
    """Outcome of running ``PerturbationGate`` on an artifact."""

    domain: str
    total: int
    killed: int
    survived: list[Perturbation]
    mutation_score: float
    node_ids: list[str]

    @property
    def passed(self) -> bool:
        return len(self.survived) == 0


def run_perturbation_gate(
    artifact: Any,
    perturb_fn: Callable[[Any], Sequence[Perturbation]],
    verify_fn: Callable[[Any], bool],
    graph: TurnGraph,
    *,
    domain: str = "generic",
    for_: str = "",
    move: str = "perturbation_gate",
    expect_kill: bool = True,
) -> PerturbationReport:
    """Run adversarial perturbations and commit surviving mutants as ``TurnGraph`` miss nodes.

    Parameters
    ----------
    expect_kill:
        When ``True`` (code/SQL/claim mutation testing), a perturbation is expected
        to FAIL ``verify_fn`` (be killed). If ``verify_fn`` still returns ``True``,
        the mutant survived and is committed as a ``miss`` node.
        When ``False`` (math boundary/counterexample probing), every probe is
        expected to PASS ``verify_fn``. If ``verify_fn`` returns ``False`` or raises,
        a counterexample was found and is committed as a ``miss`` node.
    """
    perturbations = list(perturb_fn(artifact))
    survived: list[Perturbation] = []
    node_ids: list[str] = []

    for p in perturbations:
        try:
            verdict = bool(verify_fn(p.mutated))
        except Exception as exc:
            _LOG.warning("perturbation_gate.%s verifier raised %s: %s", p.perturbation_id, type(exc).__name__, exc)
            verdict = False
            if not expect_kill:
                survived.append(p)
                node_ids.append(
                    graph.add(
                        "miss",
                        {
                            "subtype": "perturbation_counterexample",
                            "domain": p.domain or domain,
                            "perturbation_id": p.perturbation_id,
                            "description": p.description,
                            "error": f"{type(exc).__name__}: {exc}",
                            **p.metadata,
                        },
                        move=move,
                        for_=for_,
                    )
                )
                continue

        is_failure = verdict if expect_kill else (not verdict)
        if is_failure:
            survived.append(p)
            node_ids.append(
                graph.add(
                    "miss",
                    {
                        "subtype": "surviving_perturbation" if expect_kill else "perturbation_counterexample",
                        "domain": p.domain or domain,
                        "perturbation_id": p.perturbation_id,
                        "description": p.description,
                        **p.metadata,
                    },
                    move=move,
                    for_=for_,
                )
            )

    total = len(perturbations)
    killed = total - len(survived)
    score = round(killed / total, 4) if total > 0 else 1.0

    if not survived:
        node_ids.append(
            graph.add(
                "evidence",
                {
                    "status": "done",
                    "subtype": "perturbation_gate",
                    "domain": domain,
                    "total": total,
                    "killed": killed,
                    "mutation_score": score,
                },
                move=move,
                for_=for_,
            )
        )

    return PerturbationReport(
        domain=domain,
        total=total,
        killed=killed,
        survived=survived,
        mutation_score=score,
        node_ids=node_ids,
    )


# ---------------------------------------------------------------------------
# Built-in domain adapters (general, language-agnostic)
# ---------------------------------------------------------------------------

_CODE_SWAPS: tuple[tuple[str, str], ...] = (
    ("<=", "<"),
    (">=", ">"),
    ("==", "!="),
    ("!=", "=="),
    (" and ", " or "),
    (" && ", " || "),
    ("True", "False"),
    ("true", "false"),
    ("404", "200"),
)


def code_perturbations(code: str) -> list[Perturbation]:
    """Generate language-agnostic operator and constant mutations for source code."""
    out: list[Perturbation] = []
    idx = 0
    for old, new in _CODE_SWAPS:
        if old in code:
            idx += 1
            mutated = code.replace(old, new, 1)
            out.append(
                Perturbation(
                    perturbation_id=f"code_mut_{idx:02d}",
                    domain="code",
                    description=f"replace '{old}' with '{new}'",
                    mutated=mutated,
                    metadata={"original": old, "replacement": new},
                )
            )
    return out


def math_boundary_perturbations(
    probes: Sequence[Any] = (0, 1, -1, 0.5, -0.5, 100),
) -> Callable[[Any], list[Perturbation]]:
    """Build a perturbation generator that probes a math predicate/identity at boundary values."""

    def _gen(_artifact: Any) -> list[Perturbation]:
        return [
            Perturbation(
                perturbation_id=f"math_probe_{i:02d}",
                domain="math",
                description=f"boundary probe x={val!r}",
                mutated=val,
                metadata={"probe": repr(val)},
            )
            for i, val in enumerate(probes, start=1)
        ]

    return _gen


_SQL_SWAPS: tuple[tuple[str, str], ...] = (
    ("INNER JOIN", "LEFT JOIN"),
    ("LEFT JOIN", "INNER JOIN"),
    (" AND ", " OR "),
    (" >= ", " > "),
    (" <= ", " < "),
    ("SELECT DISTINCT ", "SELECT "),
)


def sql_perturbations(query: str) -> list[Perturbation]:
    """Generate structural SQL query perturbations."""
    out: list[Perturbation] = []
    idx = 0
    for old, new in _SQL_SWAPS:
        if old in query:
            idx += 1
            out.append(
                Perturbation(
                    perturbation_id=f"sql_mut_{idx:02d}",
                    domain="sql",
                    description=f"replace '{old}' with '{new}'",
                    mutated=query.replace(old, new, 1),
                    metadata={"original": old, "replacement": new},
                )
            )
    return out


def claim_twin_perturbations(
    twins: Sequence[tuple[str, str]],
) -> Callable[[str], list[Perturbation]]:
    """Build a perturbation generator that swaps grounded values with twins."""

    def _gen(claim: str) -> list[Perturbation]:
        out: list[Perturbation] = []
        idx = 0
        for orig, twin in twins:
            if orig in claim:
                idx += 1
                out.append(
                    Perturbation(
                        perturbation_id=f"claim_twin_{idx:02d}",
                        domain="claim",
                        description=f"swap '{orig}' with twin '{twin}'",
                        mutated=claim.replace(orig, twin, 1),
                        metadata={"original": orig, "twin": twin},
                    )
                )
        return out

    return _gen
