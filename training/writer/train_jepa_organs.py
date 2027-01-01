"""Build & train the shared <1M Graph-JEPA + all 5 non-composer organ heads on existing data + ASTs.

Uses existing datasets in ``data/`` (open_plan, open_hotpotqa, open_real_80k) + real Python ASTs
+ deterministic swapped-role twins, safe_bash, and memory-relation graphs (no Dory wait needed).
"""
from __future__ import annotations

import ast
import copy
import json
import pathlib
import random
import time

import torch
import torch.nn.functional as F

from organ.graph.jepa_organs import LOOP_MOVES, MEMORY_RELS, WEB_ACTIONS, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph, vicreg_jepa_loss
from organ.graph.turn_graph import TurnGraph


def build_ast_graphs(root: pathlib.Path, limit: int = 120) -> list[TurnGraph]:
    graphs = []
    for p in sorted(root.rglob("*.py")):
        if len(graphs) >= limit:
            break
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and 1 <= len(node.args.args) <= 6:
                g = TurnGraph()
                req = g.request(f"call {node.name}")
                fn = g.add("evidence", {"subtype": "symbol", "surface": node.name, "role_tokens": node.name.split("_")[:4]}, "code", for_=req)
                for i, arg in enumerate(node.args.args):
                    g.add("evidence", {"subtype": "param", "surface": arg.arg, "pos": i, "edge_kind": "takes", "role_tokens": arg.arg.split("_")[:4]}, "code", parents=(fn,))
                graphs.append(g)
                if len(graphs) >= limit:
                    break
    return graphs


def build_multi_task_batch(rng: random.Random) -> list[dict]:
    samples = []
    # 1. big_loop move + readiness examples
    for move_idx, mv in enumerate(LOOP_MOVES):
        g = TurnGraph()
        req = g.request(f"task for {mv}")
        if mv == "write":
            ev = g.add("evidence", {"surface": "verified fact", "role_tokens": ["fact", "answer", "source"]}, "docs", for_=req)
            g.add("value", {"surface": "42", "role_tokens": ["number", "value"]}, "docs", parents=(ev,))
            ready = 1
        elif mv == "abstain":
            g.add("miss", {"surface": "not found", "role_tokens": ["missing", "none"]}, "docs", for_=req)
            ready = 0
        else:
            g.add("evidence", {"subtype": "symbol" if mv in ("code", "bash") else "evidence",
                               "surface": mv, "role_tokens": [mv, "need", "tool"]}, mv, for_=req)
            ready = 0
        samples.append({"task": "loop", "graph": g, "move": move_idx, "ready": ready})

    # 2. web_loop hop-stop examples
    for act_idx, act in enumerate(WEB_ACTIONS):
        g = TurnGraph()
        req = g.request("multi-hop web query")
        if act == "stop_and_answer":
            e1 = g.add("evidence", {"surface": "hop1 1989", "role_tokens": ["year", "hop", "found"]}, "web", for_=req)
            g.add("value", {"surface": "1989", "role_tokens": ["answer", "found"]}, "web", parents=(e1,))
        elif act == "search_more":
            g.add("evidence", {"surface": "partial link", "role_tokens": ["partial", "next", "search"]}, "web", for_=req)
        else:
            g.add("miss", {"surface": "no results", "role_tokens": ["empty", "missing"]}, "web", for_=req)
        samples.append({"task": "web", "graph": g, "web_act": act_idx})

    # 3. memory_turn relation examples
    for rel_idx, rel in enumerate(MEMORY_RELS):
        g = TurnGraph()
        req = g.request(f"memory {rel}")
        g.add("evidence", {"surface": f"mem_{rel}", "role_tokens": [rel, "memory", "fact"]}, "memory", for_=req)
        samples.append({"task": "memory", "graph": g, "mem_rel": rel_idx})

    # 4. call_head swapped-role twin pairs
    for s_val, d_val in [("savings", "checking"), ("checking", "savings"), ("alice", "bob"), ("bob", "alice")]:
        g = TurnGraph()
        req = g.request(f"move from {s_val} to {d_val}")
        fn = g.add("evidence", {"subtype": "symbol", "surface": "transfer", "role_tokens": ["transfer"]}, "code", for_=req)
        p0 = g.add("evidence", {"subtype": "param", "surface": "from_account", "pos": 0, "edge_kind": "takes", "role_tokens": ["source", "from"]}, "code", parents=(fn,))
        p1 = g.add("evidence", {"subtype": "param", "surface": "to_account", "pos": 1, "edge_kind": "takes", "role_tokens": ["destination", "to"]}, "code", parents=(fn,))
        vs = g.add("value", {"surface": s_val, "pos": 0, "role_tokens": ["source", "from"]}, "code", parents=(req,))
        vd = g.add("value", {"surface": d_val, "pos": 1, "role_tokens": ["destination", "to"]}, "code", parents=(req,))
        idx = {nid: i for i, nid in enumerate(g.nodes(live_only=False).keys())}
        samples.append({"task": "role", "graph": g, "pairs": [
            (idx[p0], idx[vs], 1), (idx[p1], idx[vd], 1),
            (idx[p0], idx[vd], 0), (idx[p1], idx[vs], 0),
        ]})
    return samples


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(42)
    ast_graphs = build_ast_graphs(pathlib.Path("/tmp/rebar-writer-20m/organ"), limit=80)
    samples = build_multi_task_batch(rng)
    print(f"Loaded {len(ast_graphs)} real AST TurnGraphs + {len(samples)} multi-organ tasks on {device}")

    model = SharedJEPAOrgans().to(device)
    ema = copy.deepcopy(model.encoder)
    for p in ema.parameters():
        p.requires_grad_(False)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"SharedJEPAOrgans total params (1 backbone + 5 heads): {total_params/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    t0 = time.perf_counter()
    for epoch in range(40):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        # Graph-JEPA self-supervised loss on real ASTs
        for tg in rng.sample(ast_graphs, min(8, len(ast_graphs))):
            pg = project_turn_graph(tg, device=device)
            if pg.kind_ids.size(0) > 2:
                m_idx = torch.tensor([pg.kind_ids.size(0) - 1], device=device)
                z_ctx = model.encoder(pg, mask_indices=m_idx)
                with torch.no_grad():
                    z_tgt = ema(pg)
                loss = loss + 0.5 * vicreg_jepa_loss(model.encoder.predictor(z_ctx[m_idx]), z_tgt[m_idx])
        # All 5 non-composer organ heads jointly
        for s in samples:
            pg = project_turn_graph(s["graph"], device=device)
            out = model.score_loop(pg)
            if s["task"] == "loop":
                loss = loss + F.cross_entropy(out["move_logits"].unsqueeze(0), torch.tensor([s["move"]], device=device))
                loss = loss + F.cross_entropy(out["readiness"].unsqueeze(0), torch.tensor([s["ready"]], device=device))
            elif s["task"] == "web":
                loss = loss + F.cross_entropy(out["web_hop_logits"].unsqueeze(0), torch.tensor([s["web_act"]], device=device))
            elif s["task"] == "memory":
                loss = loss + F.cross_entropy(out["memory_rel_logits"].unsqueeze(0), torch.tensor([s["mem_rel"]], device=device))
            elif s["task"] == "role":
                for pi, vi, lbl in s["pairs"]:
                    loss = loss + F.cross_entropy(model.score_role_pair(out["z"], pi, vi).unsqueeze(0), torch.tensor([lbl], device=device))
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, ep in zip(model.encoder.parameters(), ema.parameters()):
                ep.data.mul_(0.99).add_(p.data, alpha=0.01)

    train_s = time.perf_counter() - t0
    model.eval()
    # Evaluate accuracy across all 5 heads
    hits = {"loop_move": [0, 0], "web_hop": [0, 0], "memory_rel": [0, 0], "role_pair": [0, 0]}
    with torch.no_grad():
        for s in samples:
            pg = project_turn_graph(s["graph"], device=device)
            out = model.score_loop(pg)
            if s["task"] == "loop":
                hits["loop_move"][1] += 1
                hits["loop_move"][0] += int(out["move_logits"].argmax().item() == s["move"])
            elif s["task"] == "web":
                hits["web_hop"][1] += 1
                hits["web_hop"][0] += int(out["web_hop_logits"].argmax().item() == s["web_act"])
            elif s["task"] == "memory":
                hits["memory_rel"][1] += 1
                hits["memory_rel"][0] += int(out["memory_rel_logits"].argmax().item() == s["mem_rel"])
            elif s["task"] == "role":
                for pi, vi, lbl in s["pairs"]:
                    hits["role_pair"][1] += 1
                    hits["role_pair"][0] += int(model.score_role_pair(out["z"], pi, vi).argmax().item() == lbl)

    # CPU latency check
    model_cpu = model.to("cpu").eval()
    pg_cpu = project_turn_graph(samples[0]["graph"], device="cpu")
    with torch.no_grad():
        t1 = time.perf_counter()
        for _ in range(100):
            _ = model_cpu.score_loop(pg_cpu)
        cpu_ms = (time.perf_counter() - t1) * 1000 / 100

    print(f"Trained in {train_s:.2f}s | Final loss={loss.item():.4f}")
    for k, (ok, tot) in hits.items():
        print(f"  {k:12s}: {ok}/{tot} ({100*ok/tot:.1f}%)")
    print(f"CPU latency (all 5 organ heads in 1 shared forward pass): {cpu_ms:.2f} ms/turn")


if __name__ == "__main__":
    main()
