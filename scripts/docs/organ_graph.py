#!/usr/bin/env python3
"""Draw every organ and organelle, coloured by whether the running engine can reach it.

    python3 scripts/docs/organ_graph.py            # writes docs/architecture/organ-map.svg and .png

Reachability is the static import closure (lazy imports included) of the engine's two processes:
the API server and the tool server. "Reachable" means it can be imported, not that it is used often.
Needs graphviz. REBAR_MCP_HOME points at the tool server's checkout.
"""
import ast
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
MCP = pathlib.Path(os.environ.get("REBAR_MCP_HOME", "/data/agent-work/wt-voice-mcp"))
BASES = (ROOT, ROOT / "tool_system", MCP)
# switched off in the public configuration (REBAR_GRAPH_PLANNER, REBAR_INPUT_ACT, REBAR_INPUT_SHADOW)
OFF = {"organ/graph/loop_planner", "organ/internal/next_step", "organ/internal/observe",
       "organ/graph/act", "organ/graph/understand"}
# (head or organ, what it does, pattern over the module path); first match wins
GROUPS = [
    ("Input head", "reads what you type", r"understand|input_model|input_rust|graph/act$|turn_router|turn_intent|actionability|clause_|conversation_head|reference_source|call_grammar_rust"),
    ("Visual head", "reads pictures", r"visual|image|locate|detect|htr|ocr|chart|vision|internal/scene|spatial"),
    ("Conversation memory", "answers from past chats", r"organ/consumer|consumer_"),
    ("Output head", "writes the reply", r"graph/(compose|phrases|response_plan|surface|segments|heads)$|answer|render|grammar$|vocab|pointer|compose$|summari|cq_|window_profiles|canonical|grounding|rebar_lang"),
    ("Loop and decision", "picks the next step", r"loop_planner|next_step|observe|goals|graph/(executor|contracts|schema|store|journal|trace|calltrace|errors|multi_turn|plan)$|preconditions|pending|callset|binder|normalize|mentions|retriever|toolset|method_|dense_route|function_|pipeline_planner|schema_call|value_completion|call_binder|head_registry|head_train|contract$|protocol|paths"),
    ("Multi-turn", "long tool conversations", r"/mt_|subagent"),
    ("Memory", "what you told it", r"memory|fact|concept|internal/(carry|looks|adapters|when|who|references|ledger)|latent|depth_state|dialogue_state"),
    ("Schedule and records", "dates, money, lists", r"schedule|timex|business|record_query|structured_data"),
    ("Reasoning and maths", "derives and computes", r"reason|math|compute|steps|think|operations|program|collections|calibration|fused|fusion|discriminative|hybrid|spanselect|claim|verif|relevance|abstain|organ/rerank|reader|qa$|embedder|reranker|encoder|non_generative|looped|pcg|trunk"),
    ("Web", "searches and reads pages", r"web|research|explain"),
    ("Documents, files and sources", "Python parts; the Rust document engine is not shown", r"document|file|code_structure|source|ingest|reply_check"),
    ("Assistant", "questions about itself", r"assistant"),
]
FILL = {"live": "#c8e6c9", "off": "#ffe0a3", "unused": "#e4e4e4", "new": "#cfe2ff"}


def find(module):
    for base in BASES:
        path = base.joinpath(*module.split("."))
        for candidate in (path.with_suffix(".py"), path / "__init__.py"):
            if candidate.exists():
                return candidate


def imports(path):
    base = ROOT if path.is_relative_to(ROOT) else MCP
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = ".".join(path.relative_to(base).parts[:-node.level] + ((module,) if module else ()))
            yield module
            yield from (module + "." + a.name for a in node.names)


def reachable():
    seen, todo = set(), [ROOT / "tool_system/rebar_api.py", MCP / "rebar_mcp_server/server.py"]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for module in imports(path):
            parts = module.split(".")
            for i in range(1, len(parts) + 1):
                found = find(".".join(parts[:i]))
                if found and found not in seen:
                    todo.append(found)
    return {str(p.relative_to(ROOT))[:-3] for p in seen if p.is_relative_to(ROOT)}


def main():
    live = reachable()
    modules = sorted(str(p.relative_to(ROOT))[:-3] for d in ("organ", "model") for p in (ROOT / d).rglob("*.py")
                     if not p.name.endswith("_test.py") and p.name != "__init__.py")
    grouped = {name: [] for name, _, _ in GROUPS} | {"Other": []}
    for module in modules:
        name = next((n for n, _, pattern in GROUPS if re.search(pattern, module)), "Other")
        state = "off" if module in OFF else "live" if module in live else "unused"
        grouped[name].append((module.split("/", 1)[1].replace("graph/compose", "graph.compose").replace("graph/", "").replace("internal/", ""), state))
    grouped["Text generator (planned)"] = [("SmolLM2-360M, llama.cpp", "new")]
    notes = {n: t for n, t, _ in GROUPS} | {"Other": "", "Text generator (planned)": "drafting and advice"}
    order = {"live": 0, "off": 1, "new": 2, "unused": 3}
    out = ['digraph organs {', 'rankdir=TB; nodesep=0.25; ranksep=0.35; bgcolor=white;',
           'node [shape=plain, fontname="Helvetica"]; edge [color="#555555", penwidth=1.4];']
    for index, (name, members) in enumerate(grouped.items()):
        if not members:
            continue
        members.sort(key=lambda m: (order[m[1]], m[0]))
        columns = 1 if len(members) < 8 else 2 if len(members) < 30 else 3
        rows = [members[i:i + columns] for i in range(0, len(members), columns)]
        used = sum(state == "live" for _, state in members)
        table = [f'<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3"><TR><TD COLSPAN="{columns}">'
                 f'<B><FONT POINT-SIZE="17">{name}</FONT></B><BR/><FONT POINT-SIZE="11">{notes[name]}'
                 f' · {used}/{len(members)} reachable</FONT></TD></TR>']
        for row in rows:
            table.append("<TR>" + "".join(f'<TD ALIGN="LEFT" BGCOLOR="{FILL[s]}"><FONT POINT-SIZE="11">{m}</FONT></TD>'
                                          for m, s in row) + "<TD></TD>" * (columns - len(row)) + "</TR>")
        out.append(f'n{index} [id="{name}", label=<{"".join(table)}</TABLE>>];')
    ids = {name: f"n{i}" for i, name in enumerate(grouped)}
    legend = "".join(f'<TD BGCOLOR="{FILL[k]}">{v}</TD>' for k, v in (
        ("live", "reachable by the engine"), ("off", "switched off in public"),
        ("new", "new, not wired yet"), ("unused", "never loaded by the engine")))
    out.append(f'legend [label=<<TABLE BORDER="0" CELLSPACING="4" CELLPADDING="6"><TR>{legend}</TR></TABLE>>];')
    rows = [["Input head", "Visual head"], ["Loop and decision", "Assistant", "Multi-turn"],
            ["Memory", "Conversation memory", "Schedule and records", "Reasoning and maths"],
            ["Web", "Documents, files and sources", "Other"], ["Output head", "Text generator (planned)"]]
    present = [[ids[n] for n in row if grouped.get(n)] for row in rows]
    for row in present:
        out.append("{rank=same; " + "; ".join(row) + "}")
    for above, below in zip(present, present[1:]):
        out.append(f"{above[0]} -> {below[0]};")
    out.append(f"{present[-1][0]} -> legend [style=invis];")
    out.append("}")
    target = ROOT / "docs/architecture/organ-map"
    for fmt, extra in (("svg", []), ("png", ["-Gdpi=80"])):
        subprocess.run(["dot", f"-T{fmt}", *extra, "-o", f"{target}.{fmt}"], input="\n".join(out), text=True, check=True)
    print({name: (sum(s == "live" for _, s in m), len(m)) for name, m in grouped.items() if m})


if __name__ == "__main__":
    main()
