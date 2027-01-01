# Proven in proofs/RebarWriter.lean
"""Contract-first hierarchical planner for multi-file and multi-module tasks.

Decomposes a project specification via ``decompose_project_spec``, commits
explicit ``ModuleContract`` nodes (module name, exported signatures, and
dependencies) into ``TurnGraph`` before implementation rounds, computes a
topological build order, and verifies that generated code satisfies its
declared contract signatures via ``LanguageRegistry``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

from organ.graph.code_engram import SpecUnit, decompose_project_spec
from organ.graph.code_lang import DEFAULT_LANGUAGE_REGISTRY, LanguageRegistry
from organ.graph.turn_graph import TurnGraph


@dataclass(frozen=True)
class SignatureSpec:
    """One exported symbol signature required by a module contract."""

    name: str
    params: tuple[str, ...] = ()
    kind: str = "function"


@dataclass(frozen=True)
class ModuleContract:
    """Explicit interface contract for a single module."""

    module_name: str
    unit_id: str
    summary: str
    exports: tuple[SignatureSpec, ...] = ()
    dependencies: tuple[str, ...] = ()
    language: str = "python"


@dataclass(frozen=True)
class ContractViolation:
    """One mismatch between a ``ModuleContract`` and generated source code."""

    module_name: str
    symbol: str
    reason: str
    expected: str
    actual: str


@dataclass(frozen=True)
class ContractPlanResult:
    """Result of committing module contracts into ``TurnGraph``."""

    contracts: tuple[ModuleContract, ...]
    node_ids: tuple[str, ...]
    execution_order: tuple[str, ...]


@dataclass(frozen=True)
class ContractVerificationResult:
    """Result of verifying generated code against its ``ModuleContract``."""

    module_name: str
    passed: bool
    violations: tuple[ContractViolation, ...]
    matched_symbols: tuple[str, ...]
    node_id: str


def _slugify_module(title: str, unit_id: str) -> str:
    chars: list[str] = []
    prev_sep = False
    for ch in title.lower():
        if ch.isalnum():
            chars.append(ch)
            prev_sep = False
        elif not prev_sep and chars:
            chars.append("_")
            prev_sep = True
    slug = "".join(chars).strip("_")
    return slug or unit_id


def _parse_signature_item(raw: str) -> SignatureSpec | None:
    text = raw.strip()
    if not text:
        return None
    if "(" in text and text.endswith(")"):
        name_part, param_part = text.split("(", 1)
        name = name_part.strip()
        inner = param_part[:-1].strip()
        params = tuple(p.strip() for p in inner.split(",") if p.strip()) if inner else ()
        return SignatureSpec(name=name, params=params) if name else None
    return SignatureSpec(name=text)


def _contract_from_unit(unit: SpecUnit, default_language: str) -> ModuleContract:
    exports: list[SignatureSpec] = []
    dependencies: list[str] = []
    language = default_language
    module_name = _slugify_module(unit.title, unit.unit_id)

    for line in unit.text.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("module:"):
            val = stripped.split(":", 1)[1].strip()
            if val:
                module_name = _slugify_module(val, unit.unit_id)
        elif lower.startswith("exports:"):
            raw_items = stripped.split(":", 1)[1]
            # Split top-level commas outside parentheses.
            buf: list[str] = []
            depth = 0
            for ch in raw_items:
                if ch == "(":
                    depth += 1
                    buf.append(ch)
                elif ch == ")":
                    depth = max(0, depth - 1)
                    buf.append(ch)
                elif ch == "," and depth == 0:
                    spec = _parse_signature_item("".join(buf))
                    if spec is not None:
                        exports.append(spec)
                    buf = []
                else:
                    buf.append(ch)
            spec = _parse_signature_item("".join(buf))
            if spec is not None:
                exports.append(spec)
        elif lower.startswith("depends:"):
            raw_deps = stripped.split(":", 1)[1]
            for dep in raw_deps.split(","):
                clean = dep.strip()
                if clean:
                    dependencies.append(_slugify_module(clean, clean))
        elif lower.startswith("language:"):
            val = stripped.split(":", 1)[1].strip().lower()
            if val:
                language = val

    return ModuleContract(
        module_name=module_name,
        unit_id=unit.unit_id,
        summary=unit.title,
        exports=tuple(exports),
        dependencies=tuple(dependencies),
        language=language,
    )


def _topological_order(contracts: Sequence[ModuleContract]) -> tuple[str, ...]:
    names = [c.module_name for c in contracts]
    name_set = set(names)
    in_degree: dict[str, int] = {n: 0 for n in names}
    dependents: dict[str, list[str]] = {n: [] for n in names}

    for contract in contracts:
        for dep in contract.dependencies:
            if dep in name_set and dep != contract.module_name:
                in_degree[contract.module_name] += 1
                dependents[dep].append(contract.module_name)

    queue: deque[str] = deque(n for n in names if in_degree[n] == 0)
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(names):
        raise ValueError("Circular module dependency detected in contract plan")
    return tuple(order)


class ContractPlanner:
    """Plans and verifies module-level contracts on ``TurnGraph``."""

    def __init__(self, registry: LanguageRegistry = DEFAULT_LANGUAGE_REGISTRY) -> None:
        self.registry = registry

    def plan_contracts(
        self,
        spec_text: str,
        graph: TurnGraph,
        *,
        explicit_contracts: Sequence[ModuleContract] | None = None,
        for_node: str = "",
        default_language: str = "python",
        max_unit_chars: int = 480,
    ) -> ContractPlanResult:
        """Decompose ``spec_text`` and commit ``ModuleContract`` nodes into ``TurnGraph``."""
        if explicit_contracts is not None:
            contracts = tuple(explicit_contracts)
        else:
            units = decompose_project_spec(spec_text, max_unit_chars=max_unit_chars)
            contracts = tuple(_contract_from_unit(u, default_language) for u in units)

        execution_order = _topological_order(contracts)
        node_ids: list[str] = []
        for contract in contracts:
            payload: dict[str, Any] = {
                "kind": "module_contract",
                "module_name": contract.module_name,
                "unit_id": contract.unit_id,
                "summary": contract.summary,
                "language": contract.language,
                "dependencies": list(contract.dependencies),
                "exports": [
                    {"name": s.name, "params": list(s.params), "kind": s.kind}
                    for s in contract.exports
                ],
            }
            nid = graph.add(
                "evidence",
                payload,
                move="contract_planner",
                for_=for_node,
                reason=f"module contract committed: {contract.module_name}",
            )
            node_ids.append(nid)

        return ContractPlanResult(
            contracts=contracts,
            node_ids=tuple(node_ids),
            execution_order=execution_order,
        )

    def verify_module_code(
        self,
        contract: ModuleContract,
        source: str,
        graph: TurnGraph,
        *,
        for_node: str = "",
    ) -> ContractVerificationResult:
        """Verify that ``source`` satisfies all exported signatures of ``contract``."""
        spec = self.registry.detect(language=contract.language)

        violations: list[ContractViolation] = []
        matched: list[str] = []

        syntax_errors = spec.check_syntax(source)
        if syntax_errors:
            first = syntax_errors[0]
            violations.append(
                ContractViolation(
                    module_name=contract.module_name,
                    symbol="<syntax>",
                    reason="syntax_error",
                    expected="valid syntax",
                    actual=str(first.get("message", first)),
                )
            )
        else:
            symbols = spec.extract_symbols(source, f"{contract.module_name}")
            by_name = {sym.name: sym for sym in symbols}

            for req in contract.exports:
                found = by_name.get(req.name)
                if found is None:
                    violations.append(
                        ContractViolation(
                            module_name=contract.module_name,
                            symbol=req.name,
                            reason="missing_symbol",
                            expected=f"{req.name}({', '.join(req.params)})",
                            actual="<missing>",
                        )
                    )
                    continue

                if req.params:
                    actual_params = [
                        str(p.get("name", ""))
                        for p in found.params
                        if str(p.get("name", "")) not in ("self", "cls")
                    ]
                    if len(actual_params) != len(req.params):
                        violations.append(
                            ContractViolation(
                                module_name=contract.module_name,
                                symbol=req.name,
                                reason="param_count_mismatch",
                                expected=f"{req.name}({', '.join(req.params)})",
                                actual=f"{req.name}({', '.join(actual_params)})",
                            )
                        )
                        continue
                    missing = [p for p in req.params if p not in actual_params]
                    if missing:
                        violations.append(
                            ContractViolation(
                                module_name=contract.module_name,
                                symbol=req.name,
                                reason="missing_param",
                                expected=f"{req.name}({', '.join(req.params)})",
                                actual=f"{req.name}({', '.join(actual_params)})",
                            )
                        )
                        continue

                matched.append(req.name)

        passed = len(violations) == 0
        if passed:
            node_id = graph.add(
                "evidence",
                {
                    "kind": "contract_verified",
                    "module_name": contract.module_name,
                    "matched_symbols": matched,
                },
                move="contract_planner",
                for_=for_node,
                reason=f"contract verified: {contract.module_name}",
            )
        else:
            node_id = graph.add(
                "miss",
                {
                    "kind": "contract_violation",
                    "module_name": contract.module_name,
                    "violations": [
                        {
                            "symbol": v.symbol,
                            "reason": v.reason,
                            "expected": v.expected,
                            "actual": v.actual,
                        }
                        for v in violations
                    ],
                },
                move="contract_planner",
                for_=for_node,
                reason=f"contract violation: {contract.module_name}",
            )

        return ContractVerificationResult(
            module_name=contract.module_name,
            passed=passed,
            violations=tuple(violations),
            matched_symbols=tuple(matched),
            node_id=node_id,
        )
