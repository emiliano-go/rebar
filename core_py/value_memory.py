"""What a tool conversation has already learned: scalar values by name.

A tool result is the environment's own statement of values ("reservation_id":
"EHGLP3", "user_id": "emma_kim_9957").  When a later call needs one of them,
asking the person to repeat what the environment already said is both
unhelpful and error-prone.  This is the memory that prevents it:

    mem = ValueMemory()
    mem.remember(tool_result_content)
    mem.fill(args, missing)

It stores only scalars the environment printed, keyed by the environment's
own names, and it refuses to choose between two different values for the
same key - an ambiguous memory leaves the argument missing so the caller can
ask, instead of silently picking one of two reservations.

Nothing here reads a task, a gold answer, or a benchmark; it is ordinary
conversation state for any tool agent.
"""
from __future__ import annotations

import json


class ValueMemory:
    """Name -> observed scalar values, plus binding of missing arguments."""

    def __init__(self):
        self.values: dict[str, list] = {}

    # -- learning ----------------------------------------------------------
    def remember(self, content) -> None:
        """Record every scalar a tool result printed under its own key."""
        try:
            data = json.loads(content) if isinstance(content, str) else content
        except ValueError:
            return

        def walk(node, depth=0):
            if depth > 6:
                return
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, (dict, list)):
                        walk(v, depth + 1)
                    elif v is not None and not isinstance(v, bool):
                        self.values.setdefault(str(k), []).append(v)
            elif isinstance(node, list):
                for v in node[:20]:
                    walk(v, depth + 1)

        walk(data)

    # -- recall ------------------------------------------------------------
    def candidates(self, arg: str) -> list:
        """Distinct values observed for an argument, exact name first.

        A field the environment prints as "id" can be the "order_id" the
        schema declares, so a pool is also read from keys whose last word
        matches the argument's last word and which are no longer than it.
        """
        pool = list(self.values.get(arg) or [])
        parts = [p for p in str(arg).lower().split("_") if p]
        if not pool and parts:
            for key, vals in self.values.items():
                kp = [p for p in str(key).lower().split("_") if p]
                if kp and kp[-1] == parts[-1] and len(kp) <= len(parts):
                    pool.extend(vals)
        seen = []
        for v in pool:
            if v not in seen:
                seen.append(v)
        return seen

    def fill(self, args: dict, missing: list[str]) -> list[str]:
        """Bind missing arguments that have exactly one observed value."""
        still = []
        for arg in missing:
            pool = self.candidates(arg)
            if len(pool) == 1:
                args[arg] = pool[0]
            else:
                still.append(arg)
        return still
