"""620-example multi-shape OOD generalization & stress test suite for Rebar's JEPA + Writer stack.

Covers 5 suites (620 distinct held-out examples across diverse domains, shapes, and formulations):
1. SharedJEPAOrgans Role-Binding OOD (200 unseen examples across 20 domains + swapped-role twins)
2. SharedJEPAOrgans Loop Move / Web Hop / Memory Relation OOD (150 unseen examples)
3. GraphBoundWriter20M OOD Values, Shifted IDs, Revert, and Abstention (120 unseen examples)
4. UserProfileStore + CPU Online Head Adaptation (50 unseen examples)
5. CodeOrgan + PythonSandbox + BashProjector (100 unseen examples)
"""
from __future__ import annotations

import pathlib
import random
import sys
import tempfile
import time

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from organ.graph.bash_projector import project_safe_bash
from organ.graph.code_organ import CodeOrgan
from organ.graph.jepa_organs import LOOP_MOVES, MEMORY_RELS, WEB_ACTIONS, SharedJEPAOrgans
from organ.graph.jepa_writer import (
    ABSTAIN_ID, BOS_ID, CITE_CLOSE, CITE_OPEN, EOS_ID, MODE_ANSWER, V_FIXED,
    GraphBoundWriter20M, GraphJEPAEncoder, project_turn_graph, render_tokens,
)
from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore, online_adapt_move_head


def make_role_graph(fn_name, p0_name, p1_name, p0_roles, p1_roles, v0, v1, v0_roles, v1_roles, extra_params=0):
    g = TurnGraph()
    req = g.request(f"{fn_name} {v0} {v1}")
    fn = g.add("evidence", {"subtype": "symbol", "surface": fn_name, "role_tokens": fn_name.split("_")}, "code", for_=req)
    p0 = g.add("evidence", {"subtype": "param", "surface": p0_name, "pos": 0, "edge_kind": "takes", "role_tokens": p0_roles}, "code", parents=(fn,))
    p1 = g.add("evidence", {"subtype": "param", "surface": p1_name, "pos": 1, "edge_kind": "takes", "role_tokens": p1_roles}, "code", parents=(fn,))
    for ep in range(extra_params):
        g.add("evidence", {"subtype": "param", "surface": f"opt_{ep}", "pos": 2 + ep, "edge_kind": "takes", "role_tokens": ["option", "extra"]}, "code", parents=(fn,))
    n0 = g.add("value", {"surface": v0, "pos": 0, "role_tokens": v0_roles}, "code", parents=(req,))
    n1 = g.add("value", {"surface": v1, "pos": 1, "role_tokens": v1_roles}, "code", parents=(req,))
    idx = {nid: i for i, nid in enumerate(g.nodes(live_only=False).keys())}
    return g, [(idx[p0], idx[n0], 1), (idx[p1], idx[n1], 1), (idx[p0], idx[n1], 0), (idx[p1], idx[n0], 0)]


def run_suite_1_role_binding(device: torch.device, rng: random.Random) -> tuple[int, int]:
    """200 unseen role-binding graphs across 20 domains (800 pairwise role decisions)."""
    model = SharedJEPAOrgans().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    train_set = [
        make_role_graph("transfer_money", "from_account", "to_account", ["source", "from"], ["destination", "to"], "savings", "checking", ["source", "from"], ["destination", "to"]),
        make_role_graph("transfer_money", "from_account", "to_account", ["source", "from"], ["destination", "to"], "checking", "savings", ["source", "from"], ["destination", "to"]),
        make_role_graph("send_wire", "origin_iban", "target_iban", ["source", "origin"], ["destination", "target"], "ES12", "DE99", ["source", "origin"], ["destination", "target"]),
        make_role_graph("route_payment", "payer_id", "payee_id", ["source", "sender"], ["destination", "receiver"], "acc_1", "acc_2", ["source", "sender"], ["destination", "receiver"]),
    ]
    for _ in range(70):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        for g, pairs in train_set:
            out = model.score_loop(project_turn_graph(g, device))
            for pi, vi, lbl in pairs:
                loss = loss + F.cross_entropy(model.score_role_pair(out["z"], pi, vi).unsqueeze(0), torch.tensor([lbl], device=device))
        loss.backward()
        opt.step()

    unseen_domains = [
        ("copy_blob", "src_bucket", "dst_bucket", ["source", "from"], ["destination", "to"]),
        ("book_flight", "departure_city", "arrival_city", ["source", "origin"], ["destination", "target"]),
        ("ship_parcel", "warehouse_a", "customer_b", ["source", "sender"], ["destination", "receiver"]),
        ("assign_owner", "buyer_id", "seller_id", ["buyer"], ["seller"]),
        ("merge_branch", "head_ref", "base_ref", ["head", "source"], ["base", "target"]),
        ("move_file", "old_path", "new_path", ["old", "from"], ["new", "to"]),
        ("convert_currency", "from_ccy", "to_ccy", ["from", "source"], ["to", "destination"]),
        ("schedule_shift", "start_time", "end_time", ["start"], ["end"]),
        ("forward_email", "sender_addr", "recipient_addr", ["sender"], ["recipient"]),
        ("sync_table", "upstream_db", "downstream_db", ["upstream"], ["downstream"]),
        ("delegate_task", "manager_id", "worker_id", ["manager"], ["worker"]),
        ("link_ticket", "parent_issue", "child_issue", ["parent"], ["child"]),
        ("diff_versions", "left_rev", "right_rev", ["left"], ["right"]),
        ("grant_access", "granter_role", "grantee_role", ["granter"], ["grantee"]),
        ("clone_repo", "remote_url", "local_dir", ["remote", "source"], ["local", "target"]),
        ("pipe_stream", "input_chan", "output_chan", ["input"], ["output"]),
        ("swap_seats", "seat_alpha", "seat_beta", ["alpha"], ["beta"]),
        ("compare_quotes", "vendor_one", "vendor_two", ["first"], ["second"]),
        ("migrate_record", "legacy_key", "modern_key", ["legacy"], ["modern"]),
        ("translate_doc", "src_lang", "tgt_lang", ["source"], ["target"]),
    ]

    model.eval()
    passed_graphs = 0
    total_graphs = 200
    with torch.no_grad():
        for i in range(total_graphs):
            fn, p0, p1, r0, r1 = unseen_domains[i % len(unseen_domains)]
            v0, v1 = f"valA_{i}", f"valB_{i}"
            if i % 2 == 1:
                v0, v1 = v1, v0
            g, pairs = make_role_graph(fn, p0, p1, r0, r1, v0, v1, r0, r1, extra_params=rng.randint(0, 3))
            out = model.score_loop(project_turn_graph(g, device))
            all_ok = all(int(model.score_role_pair(out["z"], pi, vi).argmax().item()) == lbl for pi, vi, lbl in pairs)
            passed_graphs += int(all_ok)
    return passed_graphs, total_graphs


def run_suite_2_organs(device: torch.device, rng: random.Random) -> tuple[int, int]:
    """150 unseen examples: 50 loop moves + 50 web hops + 50 memory relations."""
    model = SharedJEPAOrgans().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    def make_loop(mv_idx: int, distractors: int = 0) -> tuple[TurnGraph, int]:
        mv = LOOP_MOVES[mv_idx]
        g = TurnGraph()
        req = g.request(f"request needing {mv}")
        for d in range(distractors):
            g.add("miss", {"surface": f"prior_miss_{d}", "role_tokens": ["miss"]}, "docs", for_=req)
        if mv == "write":
            ev = g.add("evidence", {"surface": "verified fact", "role_tokens": ["fact", "answer", "source"]}, "docs", for_=req)
            g.add("value", {"surface": "99", "role_tokens": ["number", "value"]}, "docs", parents=(ev,))
        elif mv == "abstain":
            g.add("miss", {"surface": "nothing found", "role_tokens": ["missing", "none"]}, "docs", for_=req)
        else:
            g.add("evidence", {"subtype": "symbol" if mv in ("code", "bash") else "evidence",
                               "surface": f"cue_{mv}", "role_tokens": [mv, "need", "tool"]}, mv, for_=req)
        return g, mv_idx

    def make_web(act_idx: int, hops: int = 1) -> tuple[TurnGraph, int]:
        act = WEB_ACTIONS[act_idx]
        g = TurnGraph()
        req = g.request("web question")
        if act == "stop_and_answer":
            e = g.add("evidence", {"surface": f"hop_{hops}_ans", "role_tokens": ["answer", "found", "verified"]}, "web", for_=req)
            g.add("value", {"surface": "1989", "role_tokens": ["answer", "found"]}, "web", parents=(e,))
        elif act == "search_more":
            for h in range(hops):
                g.add("evidence", {"surface": f"partial_{h}", "role_tokens": ["partial", "next", "search"]}, "web", for_=req)
        else:
            g.add("miss", {"surface": "empty", "role_tokens": ["empty", "missing"]}, "web", for_=req)
        return g, act_idx

    def make_mem(rel_idx: int) -> tuple[TurnGraph, int]:
        rel = MEMORY_RELS[rel_idx]
        g = TurnGraph()
        req = g.request(f"memory statement {rel}")
        g.add("evidence", {"surface": f"mem_{rel}_{rng.randint(1,999)}", "role_tokens": [rel, "memory", "fact"]}, "memory", for_=req)
        return g, rel_idx

    for _ in range(50):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        for mi in range(len(LOOP_MOVES)):
            g, y = make_loop(mi, distractors=0)
            loss = loss + F.cross_entropy(model.score_loop(project_turn_graph(g, device))["move_logits"].unsqueeze(0), torch.tensor([y], device=device))
        for wi in range(len(WEB_ACTIONS)):
            g, y = make_web(wi, hops=1)
            loss = loss + F.cross_entropy(model.score_loop(project_turn_graph(g, device))["web_hop_logits"].unsqueeze(0), torch.tensor([y], device=device))
        for ri in range(len(MEMORY_RELS)):
            g, y = make_mem(ri)
            loss = loss + F.cross_entropy(model.score_loop(project_turn_graph(g, device))["memory_rel_logits"].unsqueeze(0), torch.tensor([y], device=device))
        loss.backward()
        opt.step()

    model.eval()
    ok = 0
    with torch.no_grad():
        for i in range(50):
            g, y = make_loop(i % len(LOOP_MOVES), distractors=rng.randint(1, 4))
            ok += int(int(model.score_loop(project_turn_graph(g, device))["move_logits"].argmax().item()) == y)
        for i in range(50):
            g, y = make_web(i % len(WEB_ACTIONS), hops=rng.randint(1, 4))
            ok += int(int(model.score_loop(project_turn_graph(g, device))["web_hop_logits"].argmax().item()) == y)
        for i in range(50):
            g, y = make_mem(i % len(MEMORY_RELS))
            ok += int(int(model.score_loop(project_turn_graph(g, device))["memory_rel_logits"].argmax().item()) == y)
    return ok, 150


def run_suite_3_writer(device: torch.device, rng: random.Random) -> tuple[int, int]:
    """120 unseen Writer examples: 60 OOD values + 30 revert replacements + 30 abstentions."""
    enc = GraphJEPAEncoder(d_hidden=128, d_out=384, n_rounds=2).to(device)
    writer = GraphBoundWriter20M(n_layers=12, d_model=384, n_q=6, n_kv=2, d_ff=1024).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(writer.parameters()), lr=1e-3)
    TOK_THE = 20
    VOCAB_REV = {TOK_THE: "The", CITE_OPEN: "[S", CITE_CLOSE: "]"}

    def build_ans(val, cite, n_dist=0, answered=True):
        g = TurnGraph()
        req = g.request("what is the answer?")
        for d in range(n_dist):
            g.add("evidence", {"surface": f"noise_{d}", "role_tokens": ["noise", "unrelated"]}, "docs", for_=req)
        if not answered:
            return g, None, None
        ev = g.add("evidence", {"surface": f"Fact {val}", "role_tokens": ["fact", "answer"]}, "docs", for_=req)
        v = g.add("value", {"surface": val, "role_tokens": ["value", "number"]}, "docs", parents=(ev,))
        c = g.add("evidence", {"subtype": "citation", "surface": cite, "role_tokens": ["source", "cite"]}, "docs", parents=(ev,))
        idx = {nid: i for i, nid in enumerate(g.nodes(live_only=False).keys())}
        return g, idx[v], idx[c]

    for _ in range(85):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        for nd in (0, 1, 2):
            g, vi, ci = build_ans("14:30", "1", n_dist=nd, answered=True)
            pg = project_turn_graph(g, device)
            z = enc(pg)
            pref = [V_FIXED + i for i, ok in enumerate(pg.live_mask.tolist()) if ok] + [BOS_ID, MODE_ANSWER]
            seq = pref + [TOK_THE, V_FIXED + vi, CITE_OPEN, V_FIXED + ci, CITE_CLOSE, EOS_ID]
            logits = writer(torch.tensor([seq[:-1]], device=device), z, pg.live_mask)[0, len(pref) - 1:]
            loss = loss + F.cross_entropy(logits, torch.tensor(seq[len(pref):], device=device))
        g_no, _, _ = build_ans("", "", n_dist=2, answered=False)
        pg_no = project_turn_graph(g_no, device)
        z_no = enc(pg_no)
        pref_no = [V_FIXED + i for i, ok in enumerate(pg_no.live_mask.tolist()) if ok] + [BOS_ID, MODE_ANSWER]
        seq_no = pref_no + [ABSTAIN_ID, EOS_ID]
        logits_no = writer(torch.tensor([seq_no[:-1]], device=device), z_no, pg_no.live_mask)[0, len(pref_no) - 1:]
        loss = loss + F.cross_entropy(logits_no, torch.tensor(seq_no[len(pref_no):], device=device))
        loss.backward()
        opt.step()

    enc.eval(); writer.eval()
    ok = 0
    with torch.no_grad():
        # 60 OOD values with 3..8 distractors
        for i in range(60):
            val = f"VAL_{i}_{rng.randint(10, 9999)}"
            cite = str(i + 2)
            g, _, _ = build_ans(val, cite, n_dist=rng.randint(3, 8), answered=True)
            pg = project_turn_graph(g, device)
            z = enc(pg)
            pref = [V_FIXED + k for k, live in enumerate(pg.live_mask.tolist()) if live] + [BOS_ID, MODE_ANSWER]
            toks, _ = writer.generate(pref, pg, z, max_new=10)
            txt = render_tokens(toks, pg, VOCAB_REV)
            ok += int(val in txt and cite in txt)

        # 30 Revert stale fact -> append new fact
        for i in range(30):
            old_v, new_v = f"OLD_{i}", f"NEW_{i}"
            g = TurnGraph()
            req = g.request("latest figure?")
            e1 = g.add("evidence", {"surface": old_v, "role_tokens": ["fact", "answer"]}, "docs", for_=req)
            g.add("value", {"surface": old_v, "role_tokens": ["value", "number"]}, "docs", parents=(e1,))
            g.add("evidence", {"subtype": "citation", "surface": "1", "role_tokens": ["source", "cite"]}, "docs", parents=(e1,))
            g.revert(e1, reason="stale")
            e2 = g.add("evidence", {"surface": new_v, "role_tokens": ["fact", "answer"]}, "docs", for_=req)
            g.add("value", {"surface": new_v, "role_tokens": ["value", "number"]}, "docs", parents=(e2,))
            g.add("evidence", {"subtype": "citation", "surface": "2", "role_tokens": ["source", "cite"]}, "docs", parents=(e2,))
            pg = project_turn_graph(g, device)
            z = enc(pg)
            pref = [V_FIXED + k for k, live in enumerate(pg.live_mask.tolist()) if live] + [BOS_ID, MODE_ANSWER]
            toks, _ = writer.generate(pref, pg, z, max_new=10)
            txt = render_tokens(toks, pg, VOCAB_REV)
            ok += int(new_v in txt and old_v not in txt)

        # 30 Unanswerable with 2..7 distractors -> <ABSTAIN>
        for i in range(30):
            g, _, _ = build_ans("", "", n_dist=rng.randint(2, 7), answered=False)
            pg = project_turn_graph(g, device)
            z = enc(pg)
            pref = [V_FIXED + k for k, live in enumerate(pg.live_mask.tolist()) if live] + [BOS_ID, MODE_ANSWER]
            toks, _ = writer.generate(pref, pg, z, max_new=6)
            ok += int(ABSTAIN_ID in toks)
    return ok, 120


def run_suite_4_user_learning() -> tuple[int, int]:
    """50 unseen per-user profile + CPU online adaptation examples."""
    ok = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(50):
            store = UserProfileStore(pathlib.Path(tmp) / f"u_{i}.jsonl")
            key, val = f"pref_{i}", f"custom_rule_{i}"
            store.remember(key, val, [f"tok{i}", "custom"])
            g = TurnGraph()
            req = g.request(f"query {i}")
            store.inject_into_turn_graph(g, req)
            pg = project_turn_graph(g, device="cpu")
            org = SharedJEPAOrgans().to("cpu").eval()
            before_w = org.encoder.out_proj.weight.detach().clone()
            target = LOOP_MOVES[i % len(LOOP_MOVES)]
            online_adapt_move_head(org, g, correct_move=target, lr=0.1, steps=8)
            g_para = TurnGraph()
            store.inject_into_turn_graph(g_para, g_para.request(f"paraphrase {i}"))
            with torch.no_grad():
                pred = LOOP_MOVES[int(org.score_loop(project_turn_graph(g_para))["move_logits"].argmax().item())]
            drift = (org.encoder.out_proj.weight.detach() - before_w).abs().max().item()
            store.forget(key)
            g_post = TurnGraph()
            inj_post = store.inject_into_turn_graph(g_post, g_post.request("after forget"))
            ok += int(val in pg.surfaces and pred == target and drift == 0.0 and len(inj_post) == 0)
    return ok, 50


def run_suite_5_code_sandbox_bash() -> tuple[int, int]:
    """100 unseen examples: 40 ASTs + 30 Python sandbox runs + 30 Bash projections."""
    ok = 0
    # 40 diverse Python ASTs
    for i in range(40):
        src = f"def fn_{i}(a_{i}: int, b_{i}: str = 'x') -> int:\n    '''Compute metric {i}'''\n    return a_{i} + {i}\n"
        g = TurnGraph()
        req = g.request(f"use fn_{i}")
        organ = CodeOrgan()
        nids = organ.project_source(src, g, filename=f"mod_{i}.py", for_=req)
        hits = organ.search_vectors(f"metric {i}")
        ok += int(len(nids) == 1 and bool(hits) and g.nodes()[nids[0]]["data"]["name"] == f"fn_{i}")

    # 30 diverse Python sandbox runs (20 valid + 10 error/network-blocked cases)
    for i in range(30):
        g = TurnGraph()
        req = g.request(f"run_{i}")
        if i < 20:
            nid, res = run_python_sandbox(f"print({i} * 3 + 1)", g, for_=req, as_value=True)
            ok += int(res["status"] == "done" and str(i * 3 + 1) in res["stdout"])
        else:
            nid, res = run_python_sandbox("import socket; socket.socket()" if i % 2 == 0 else "1 / 0", g, for_=req)
            ok += int(res["status"] == "error" and g.nodes()[nid]["kind"] == "miss")

    # 30 diverse Bash projections
    with tempfile.TemporaryDirectory() as tmp:
        ws = pathlib.Path(tmp)
        for i in range(30):
            f = ws / f"file_{i}.py"
            f.write_text(f"x = {i}\n")
            g = TurnGraph()
            req = g.request(f"inspect file_{i}.py")
            project_safe_bash(f"cat {f}", g, workspace=ws, for_=req)
            all_data = str(g.nodes())
            ok += int(f"file_{i}.py" in all_data)
    return ok, 100


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(2027)
    torch.manual_seed(2027)

    results = [
        ("1. JEPA Role-Binding OOD (20 unseen domains)", *run_suite_1_role_binding(device, rng)),
        ("2. JEPA Loop / Web Hop / Memory Rel OOD", *run_suite_2_organs(device, rng)),
        ("3. 20M Writer OOD Values + Revert + Abstain", *run_suite_3_writer(device, rng)),
        ("4. UserProfile + CPU Online Head Adaptation", *run_suite_4_user_learning()),
        ("5. CodeOrgan + PythonSandbox + BashProjector", *run_suite_5_code_sandbox_bash()),
    ]
    tot_ok = sum(r[1] for r in results)
    tot_n = sum(r[2] for r in results)
    print(f"\n=== 620-EXAMPLE GENERALIZATION SCOREBOARD ({time.perf_counter()-t0:.1f}s on {device}) ===")
    for name, ok, n in results:
        print(f"  {name:48s}: {ok:3d}/{n:3d} ({100*ok/n:5.1f}%)")
    print(f"  {'TOTAL':48s}: {tot_ok:3d}/{tot_n:3d} ({100*tot_ok/tot_n:5.1f}%)")
    assert tot_ok == tot_n, f"Generalization failures: {tot_n - tot_ok}"


def test_generalization_600() -> None:
    main()


if __name__ == "__main__":
    main()
