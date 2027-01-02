"""Train, OOD-evaluate, and record all 4 tiny support heads on local GPU/CPU.

Trains on top of the shared ``SharedJEPAOrgans`` Graph-JEPA encoder:
1. ``CodeHead`` (``organ/graph/code_head.py``): ``CODE_ACTIONS`` + live target symbol.
2. ``PRMHead`` (``organ/graph/support_heads.py``): verified vs. dead-end branch states.
3. ``SemanticRerankHead`` (``organ/graph/support_heads.py``): ``(query, candidate)`` reranking.
4. ``RecoveryHead`` (``organ/graph/support_heads.py``): ``(TurnGraph + miss_node)`` -> ``RECOVERY_MOVES``.

Saves:
- ``models/support_heads/support_heads.pt``
- ``models/support_heads/training_record.json``
"""
from __future__ import annotations

import json
import pathlib
import random
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from organ.graph.code_head import CODE_ACTIONS, CodeHead
from organ.graph.jepa_organs import SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.support_heads import (
    RECOVERY_MOVES,
    PRMHead,
    RecoveryHead,
    SemanticRerankHead,
)
from organ.graph.turn_graph import TurnGraph

OUT_DIR = REPO_ROOT / "models" / "support_heads"
CKPT_PATH = OUT_DIR / "support_heads.pt"
RECORD_PATH = OUT_DIR / "training_record.json"

# Disjoint train vs. held-out OOD ecosystems and symbol/domain vocabularies.
TRAIN_LANGS = ("python", "typescript", "rust", "go", "java", "cpp", "sql")
OOD_LANGS = ("ruby", "kotlin", "swift", "elixir", "zig", "haskell", "scala")

TRAIN_SYMBOLS = (
    "parse_header", "compute_tax", "merge_chunks", "decode_frame",
    "validate_token", "index_shard", "flush_buffer", "route_packet",
    "sync_replica", "build_ast", "resolve_path", "format_date",
)
OOD_SYMBOLS = (
    "normalize_ledger", "pack_glyphs", "prune_trie", "emit_bytecode",
    "verify_merkle", "stream_audio", "render_mesh", "compact_wal",
    "dispatch_rpc", "check_invariant", "fold_matrix", "mount_volume",
)

TRAIN_DEPS = ("numpy", "pydantic", "tokio", "axios", "jackson", "grpc", "sqlalchemy")
OOD_DEPS = ("nokogiri", "ktor", "alamofire", "ecto", "raylib", "aeson", "circe")

TRAIN_DOMAINS = (
    ("auth", "session", "jwt", "oauth"),
    ("billing", "invoice", "ledger", "charge"),
    ("storage", "bucket", "snapshot", "block"),
    ("network", "socket", "proxy", "tls"),
    ("search", "query", "ranking", "corpus"),
    ("compiler", "lexer", "parser", "ir"),
)
OOD_DOMAINS = (
    ("telemetry", "span", "trace", "metric"),
    ("robotics", "joint", "kinematics", "servo"),
    ("genomics", "codon", "contig", "primer"),
    ("acoustics", "filter", "spectrum", "gain"),
    ("graphics", "shader", "vertex", "texture"),
    ("scheduler", "cron", "queue", "worker"),
)


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _compute_auroc(probs: list[float], labels: list[int]) -> float:
    """Exact Mann-Whitney U / rank-based AUROC."""
    pos = [p for p, y in zip(probs, labels) if y == 1]
    neg = [p for p, y in zip(probs, labels) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _node_index_map(graph: TurnGraph) -> dict[str, int]:
    return {nid: i for i, nid in enumerate(graph.nodes(live_only=False).keys())}


def _add_distractor_nodes(
    graph: TurnGraph,
    req_id: str,
    rng: random.Random,
    symbols: tuple[str, ...],
    lang: str,
    n_live: int = 2,
    add_reverted: bool = True,
) -> None:
    for i in range(n_live):
        sym = rng.choice(symbols)
        s_id = graph.add(
            "evidence",
            {
                "subtype": "symbol",
                "surface": f"{sym}_{i}",
                "pos": i,
                "role_tokens": ["helper", "context", lang, sym.split("_")[0]],
            },
            "code",
            for_=req_id,
        )
        if rng.random() < 0.5:
            graph.add(
                "evidence",
                {
                    "subtype": "param",
                    "surface": f"arg_{i}",
                    "pos": i,
                    "edge_kind": "takes",
                    "role_tokens": ["param", "input", lang],
                },
                "code",
                parents=(s_id,),
            )
    if add_reverted:
        stale_id = graph.add(
            "evidence",
            {
                "subtype": "symbol",
                "surface": f"stale_{rng.choice(symbols)}",
                "failed": True,
                "role_tokens": ["stale", "reverted", "symbol", lang],
            },
            "code",
            for_=req_id,
        )
        graph.revert(stale_id, reason="stale_attempt")


# ---------------------------------------------------------------------------
# 1. CodeHead dataset & training
# ---------------------------------------------------------------------------

def build_code_head_dataset(
    n_total: int,
    rng: random.Random,
    *,
    is_ood: bool,
) -> list[dict[str, Any]]:
    langs = OOD_LANGS if is_ood else TRAIN_LANGS
    symbols = OOD_SYMBOLS if is_ood else TRAIN_SYMBOLS
    deps = OOD_DEPS if is_ood else TRAIN_DEPS
    samples: list[dict[str, Any]] = []

    for i in range(n_total):
        act_idx = i % len(CODE_ACTIONS)
        action = CODE_ACTIONS[act_idx]
        lang = rng.choice(langs)
        sym = rng.choice(symbols)
        dep = rng.choice(deps)

        g = TurnGraph()
        req = g.request(f"[{lang}] coding step for {sym}")
        _add_distractor_nodes(
            g, req, rng, symbols, lang, n_live=rng.randint(2, 3), add_reverted=(i % 2 == 0)
        )

        if action == "patch_fn":
            target_id = g.add(
                "evidence",
                {
                    "subtype": "symbol",
                    "surface": sym,
                    "failed": True,
                    "pos": rng.randint(1, 5),
                    "role_tokens": ["symbol", "bug", "patch", "function", lang],
                },
                "code",
                for_=req,
            )
            g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"AssertionError in {sym}",
                    "failed": True,
                    "edge_kind": "extracted_from",
                    "role_tokens": ["error", "traceback", "failing", "assertion"],
                },
                "bash",
                parents=(target_id,),
            )
        elif action == "create_file":
            target_id = g.add(
                "miss",
                {
                    "subtype": "symbol",
                    "surface": f"new_{sym}.{lang[:2]}",
                    "failed": True,
                    "pos": 0,
                    "role_tokens": ["missing", "file", "create", "new_module", lang],
                },
                "code",
                for_=req,
            )
        elif action == "run_test":
            target_id = g.add(
                "evidence",
                {
                    "subtype": "symbol",
                    "surface": f"test_{sym}",
                    "emitted": True,
                    "cited": True,
                    "pos": rng.randint(1, 4),
                    "role_tokens": ["symbol", "patched", "verify", "run_test", lang],
                },
                "code",
                for_=req,
            )
            g.add(
                "value",
                {
                    "surface": "diff_applied",
                    "emitted": True,
                    "edge_kind": "cites",
                    "role_tokens": ["edited", "ready", "test_suite"],
                },
                "code",
                parents=(target_id,),
            )
        elif action == "install_dep":
            target_id = g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"ModuleNotFoundError: {dep}",
                    "failed": True,
                    "pos": 1,
                    "role_tokens": ["import", "dependency", "install", "package", dep],
                },
                "bash",
                for_=req,
            )
        else:  # ask_clarify
            target_id = g.add(
                "miss",
                {
                    "surface": f"ambiguous requirement for {sym}",
                    "failed": True,
                    "pos": 0,
                    "role_tokens": ["ambiguous", "spec", "clarify", "user_question"],
                },
                "docs",
                for_=req,
            )
            g.add(
                "value",
                {
                    "surface": "option_a_or_b",
                    "role_tokens": ["conflict", "choice", "unclear"],
                },
                "docs",
                parents=(target_id,),
            )

        idx_map = _node_index_map(g)
        samples.append(
            {
                "graph": g,
                "action_idx": act_idx,
                "target_idx": idx_map[target_id],
            }
        )
    rng.shuffle(samples)
    return samples


def train_code_head(
    organs: SharedJEPAOrgans,
    device: torch.device,
    rng: random.Random,
) -> tuple[CodeHead, dict[str, Any]]:
    t0 = time.perf_counter()
    train_data = build_code_head_dataset(640, rng, is_ood=False)
    val_data = build_code_head_dataset(160, rng, is_ood=True)

    # Pre-encode graphs with frozen shared JEPA encoder
    with torch.no_grad():
        train_enc = []
        for s in train_data:
            pg = project_turn_graph(s["graph"], device=device)
            z = organs.encoder(pg)
            train_enc.append((z, pg.live_mask, s["action_idx"], s["target_idx"]))
        val_enc = []
        for s in val_data:
            pg = project_turn_graph(s["graph"], device=device)
            z = organs.encoder(pg)
            val_enc.append((z, pg.live_mask, s["action_idx"], s["target_idx"]))

    d_in = train_enc[0][0].size(-1)
    head = CodeHead(d_in=d_in, d_hidden=256).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)

    final_loss = 0.0
    for _epoch in range(25):
        rng.shuffle(train_enc)
        epoch_loss = 0.0
        for i in range(0, len(train_enc), 32):
            batch = train_enc[i : i + 32]
            opt.zero_grad()
            loss = torch.tensor(0.0, device=device)
            for z, mask, act_y, sym_y in batch:
                act_logits, sym_logits = head(z, mask)
                loss = loss + F.cross_entropy(
                    act_logits.unsqueeze(0), torch.tensor([act_y], device=device)
                )
                loss = loss + F.cross_entropy(
                    sym_logits.unsqueeze(0), torch.tensor([sym_y], device=device)
                )
            loss = loss / len(batch)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(batch)
        final_loss = epoch_loss / len(train_enc)

    head.eval()
    act_ok = 0
    sym_ok = 0
    both_ok = 0
    with torch.no_grad():
        for z, mask, act_y, sym_y in val_enc:
            act_logits, sym_logits = head(z, mask)
            a_hit = int(act_logits.argmax().item() == act_y)
            s_hit = int(sym_logits.argmax().item() == sym_y)
            act_ok += a_hit
            sym_ok += s_hit
            both_ok += int(a_hit and s_hit)

    n_val = len(val_enc)
    elapsed = time.perf_counter() - t0
    metrics = {
        "params": _count_params(head),
        "train_count": len(train_enc),
        "val_count": n_val,
        "final_train_loss": round(final_loss, 5),
        "ood_action_accuracy": round(act_ok / n_val, 4),
        "ood_symbol_accuracy": round(sym_ok / n_val, 4),
        "ood_joint_accuracy": round(both_ok / n_val, 4),
        "ood_accuracy": round(both_ok / n_val, 4),
        "elapsed_seconds": round(elapsed, 3),
    }
    return head, metrics


# ---------------------------------------------------------------------------
# 2. PRMHead dataset & training
# ---------------------------------------------------------------------------

def build_prm_dataset(
    n_total: int,
    rng: random.Random,
    *,
    is_ood: bool,
) -> list[dict[str, Any]]:
    langs = OOD_LANGS if is_ood else TRAIN_LANGS
    symbols = OOD_SYMBOLS if is_ood else TRAIN_SYMBOLS
    samples: list[dict[str, Any]] = []

    for i in range(n_total):
        label = i % 2  # 1 = verified pass, 0 = dead-end
        lang = rng.choice(langs)
        sym = rng.choice(symbols)
        g = TurnGraph()
        req = g.request(f"[{lang}] branch for {sym}")

        if label == 1:
            # Optionally include an earlier reverted failure to ensure PRM respects live state
            if i % 4 == 1:
                stale_id = g.add(
                    "miss",
                    {
                        "subtype": "error",
                        "surface": "initial_fail",
                        "failed": True,
                        "role_tokens": ["error", "reverted", "retry", lang],
                    },
                    "bash",
                    for_=req,
                )
                g.revert(stale_id, reason="retried")
            ev = g.add(
                "evidence",
                {
                    "subtype": "symbol",
                    "surface": sym,
                    "emitted": True,
                    "cited": True,
                    "role_tokens": ["verified", "passed", "clean", "grounded", lang],
                },
                "code",
                for_=req,
            )
            g.add(
                "value",
                {
                    "surface": "tests_ok",
                    "emitted": True,
                    "cited": True,
                    "role_tokens": ["pass", "green", "verified", "resolved"],
                },
                "bash",
                parents=(ev,),
            )
        else:
            ev = g.add(
                "evidence",
                {
                    "subtype": "symbol",
                    "surface": sym,
                    "failed": True,
                    "role_tokens": ["broken", "dead_end", "stuck", lang],
                },
                "code",
                for_=req,
            )
            g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"fatal_error_{sym}",
                    "failed": True,
                    "role_tokens": ["crash", "timeout", "mismatch", "failed", "dead_end"],
                },
                "bash",
                parents=(ev,),
            )
            if rng.random() < 0.5:
                g.add(
                    "miss",
                    {
                        "surface": "unrecoverable_branch",
                        "failed": True,
                        "role_tokens": ["loop", "aborted", "missing"],
                    },
                    "bash",
                    for_=req,
                )

        samples.append({"graph": g, "label": label})
    rng.shuffle(samples)
    return samples


def _pool_graph(organs: SharedJEPAOrgans, graph: TurnGraph, device: torch.device) -> torch.Tensor:
    pg = project_turn_graph(graph, device=device)
    z = organs.encoder(pg)
    mask = pg.live_mask.bool()
    return z[mask].mean(dim=0) if mask.any() else z.mean(dim=0)


def train_prm_head(
    organs: SharedJEPAOrgans,
    device: torch.device,
    rng: random.Random,
) -> tuple[PRMHead, dict[str, Any]]:
    t0 = time.perf_counter()
    train_data = build_prm_dataset(640, rng, is_ood=False)
    val_data = build_prm_dataset(160, rng, is_ood=True)

    with torch.no_grad():
        x_train = torch.stack([_pool_graph(organs, s["graph"], device) for s in train_data])
        y_train = torch.tensor([s["label"] for s in train_data], dtype=torch.float32, device=device)
        x_val = torch.stack([_pool_graph(organs, s["graph"], device) for s in val_data])
        y_val = torch.tensor([s["label"] for s in val_data], dtype=torch.float32, device=device)

    head = PRMHead(d_in=x_train.size(-1), d_hidden=128).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)

    final_loss = 0.0
    n_train = x_train.size(0)
    for _epoch in range(30):
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        for i in range(0, n_train, 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            probs = head(x_train[idx])
            loss = F.binary_cross_entropy(probs, y_train[idx])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * idx.numel()
        final_loss = epoch_loss / n_train

    head.eval()
    with torch.no_grad():
        val_probs = head(x_val)
        preds = (val_probs >= 0.5).float()
        acc = float((preds == y_val).float().mean().item())
        brier = float(((val_probs - y_val) ** 2).mean().item())
        auroc = _compute_auroc(val_probs.cpu().tolist(), [int(v) for v in y_val.cpu().tolist()])

    elapsed = time.perf_counter() - t0
    metrics = {
        "params": _count_params(head),
        "train_count": n_train,
        "val_count": x_val.size(0),
        "final_train_loss": round(final_loss, 5),
        "ood_accuracy": round(acc, 4),
        "ood_auroc": round(auroc, 4),
        "ood_brier": round(brier, 5),
        "elapsed_seconds": round(elapsed, 3),
    }
    return head, metrics


# ---------------------------------------------------------------------------
# 3. SemanticRerankHead dataset & training
# ---------------------------------------------------------------------------

QUERY_INTENTS = (
    ("find_definition", "symbol", ("definition", "implement", "function")),
    ("find_error", "error", ("exception", "failure", "traceback")),
    ("find_param", "param", ("parameter", "argument", "signature")),
    ("find_value", "value", ("constant", "config", "setting")),
    ("find_evidence", "evidence", ("document", "spec", "reference")),
)


def _make_rerank_graph(
    subtype: str,
    role_tokens: list[str],
    surface: str,
    failed: bool = False,
) -> TurnGraph:
    g = TurnGraph()
    req = g.request(surface)
    g.add(
        "miss" if failed else "evidence",
        {
            "subtype": subtype,
            "surface": surface,
            "failed": failed,
            "role_tokens": role_tokens,
        },
        "docs",
        for_=req,
    )
    return g


def build_rerank_dataset(
    n_queries: int,
    rng: random.Random,
    *,
    is_ood: bool,
) -> list[dict[str, Any]]:
    if is_ood:
        domains = OOD_DOMAINS
    else:
        # Broad procedural training concept space so SemanticRerankHead learns
        # general (q * c) alignment rather than memorizing a handful of domains.
        domains = tuple(
            (f"topic_{k}", f"concept_{k}", f"entity_{k}", f"aspect_{k}")
            for k in range(256)
        )
    langs = OOD_LANGS if is_ood else TRAIN_LANGS
    groups: list[dict[str, Any]] = []

    for i in range(n_queries):
        intent_name, subtype, intent_toks = QUERY_INTENTS[i % len(QUERY_INTENTS)]
        dom = domains[i % len(domains)]
        lang = rng.choice(langs)
        is_err = subtype == "error"

        q_toks = [intent_toks[0], dom[0], dom[1], lang]
        q_graph = _make_rerank_graph(subtype, q_toks, f"query:{intent_name}:{dom[0]}", failed=is_err)

        # Positive candidate matches both structural subtype and domain/intent tokens
        pos_toks = [intent_toks[0], intent_toks[1], dom[0], dom[1], lang]
        pos_graph = _make_rerank_graph(subtype, pos_toks, f"pos:{dom[0]}", failed=is_err)

        # 3 hard negatives: wrong intent/subtype, wrong domain, or both
        other_doms = [d for d in domains if d != dom]
        other_intents = [it for it in QUERY_INTENTS if it[0] != intent_name]

        neg_graphs = []
        # Hard neg 1: same domain, wrong intent/subtype
        ni1 = rng.choice(other_intents)
        neg_graphs.append(
            _make_rerank_graph(
                ni1[1],
                [ni1[2][0], ni1[2][1], dom[0], lang],
                f"neg1:{ni1[0]}:{dom[0]}",
                failed=(ni1[1] == "error"),
            )
        )
        # Hard neg 2: same intent/subtype, wrong domain
        nd2 = rng.choice(other_doms)
        neg_graphs.append(
            _make_rerank_graph(
                subtype,
                [intent_toks[0], intent_toks[1], nd2[0], nd2[2], lang],
                f"neg2:{intent_name}:{nd2[0]}",
                failed=is_err,
            )
        )
        # Hard neg 3: wrong intent + wrong domain
        ni3 = rng.choice(other_intents)
        nd3 = rng.choice(other_doms)
        neg_graphs.append(
            _make_rerank_graph(
                ni3[1],
                [ni3[2][0], nd3[1], nd3[3], lang],
                f"neg3:{ni3[0]}:{nd3[1]}",
                failed=(ni3[1] == "error"),
            )
        )

        groups.append({"query": q_graph, "pos": pos_graph, "negs": neg_graphs})
    rng.shuffle(groups)
    return groups


def train_rerank_head(
    organs: SharedJEPAOrgans,
    device: torch.device,
    rng: random.Random,
) -> tuple[SemanticRerankHead, dict[str, Any]]:
    t0 = time.perf_counter()
    train_groups = build_rerank_dataset(640, rng, is_ood=False)
    val_groups = build_rerank_dataset(160, rng, is_ood=True)

    with torch.no_grad():
        def _encode_groups(groups: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
            q_list, c_list = [], []
            for grp in groups:
                q_emb = _pool_graph(organs, grp["query"], device)
                cands = [_pool_graph(organs, grp["pos"], device)] + [
                    _pool_graph(organs, ng, device) for ng in grp["negs"]
                ]
                q_list.append(q_emb)
                c_list.append(torch.stack(cands, dim=0))
            return torch.stack(q_list, dim=0), torch.stack(c_list, dim=0)

        q_train, c_train = _encode_groups(train_groups)  # [N, D], [N, 4, D]
        q_val, c_val = _encode_groups(val_groups)

    head = SemanticRerankHead(d_in=q_train.size(-1), d_hidden=128).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)

    n_train = q_train.size(0)
    final_loss = 0.0
    for _epoch in range(30):
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        for i in range(0, n_train, 64):
            idx = perm[i : i + 64]
            qb = q_train[idx].unsqueeze(1).expand(-1, 4, -1)  # [B, 4, D]
            cb = c_train[idx]  # [B, 4, D]
            opt.zero_grad()
            scores = head(qb.reshape(-1, qb.size(-1)), cb.reshape(-1, cb.size(-1))).view(-1, 4)
            targets = torch.zeros(scores.size(0), dtype=torch.long, device=device)
            loss = F.cross_entropy(scores, targets)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * idx.numel()
        final_loss = epoch_loss / n_train

    head.eval()
    with torch.no_grad():
        qv = q_val.unsqueeze(1).expand(-1, 4, -1)
        val_scores = head(qv.reshape(-1, qv.size(-1)), c_val.reshape(-1, c_val.size(-1))).view(-1, 4)
        top1_acc = float((val_scores.argmax(dim=-1) == 0).float().mean().item())

    elapsed = time.perf_counter() - t0
    metrics = {
        "params": _count_params(head),
        "train_count": n_train,
        "val_count": q_val.size(0),
        "train_pairs": n_train * 4,
        "val_pairs": q_val.size(0) * 4,
        "final_train_loss": round(final_loss, 5),
        "ood_top1_accuracy": round(top1_acc, 4),
        "ood_accuracy": round(top1_acc, 4),
        "elapsed_seconds": round(elapsed, 3),
    }
    return head, metrics


# ---------------------------------------------------------------------------
# 4. RecoveryHead dataset & training
# ---------------------------------------------------------------------------

def build_recovery_dataset(
    n_total: int,
    rng: random.Random,
    *,
    is_ood: bool,
) -> list[dict[str, Any]]:
    langs = OOD_LANGS if is_ood else TRAIN_LANGS
    symbols = OOD_SYMBOLS if is_ood else TRAIN_SYMBOLS
    deps = OOD_DEPS if is_ood else TRAIN_DEPS
    samples: list[dict[str, Any]] = []

    for i in range(n_total):
        move_idx = i % len(RECOVERY_MOVES)
        move = RECOVERY_MOVES[move_idx]
        lang = rng.choice(langs)
        sym = rng.choice(symbols)
        dep = rng.choice(deps)

        g = TurnGraph()
        req = g.request(f"[{lang}] recover from failure in {sym}")

        if move == "patch_fn":
            s_id = g.add(
                "evidence",
                {
                    "subtype": "symbol",
                    "surface": sym,
                    "failed": True,
                    "role_tokens": ["symbol", "function", "bug", lang],
                },
                "code",
                for_=req,
            )
            miss_id = g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"AssertionError in {sym}",
                    "failed": True,
                    "role_tokens": ["assertion", "bug", "traceback", "logic_error"],
                },
                "bash",
                parents=(s_id,),
            )
        elif move == "install_dep":
            miss_id = g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"Missing package {dep}",
                    "failed": True,
                    "role_tokens": ["modulenotfound", "package", "import", "dependency", dep],
                },
                "bash",
                for_=req,
            )
        elif move == "reread_docs":
            ev = g.add(
                "evidence",
                {
                    "surface": f"api_docs_{sym}",
                    "cited": True,
                    "role_tokens": ["docs", "reference", "api", lang],
                },
                "docs",
                for_=req,
            )
            miss_id = g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"TypeError: wrong signature for {sym}",
                    "failed": True,
                    "role_tokens": ["signature", "usage", "api", "docs", "mismatch"],
                },
                "bash",
                parents=(ev,),
            )
        elif move == "ask_user":
            miss_id = g.add(
                "miss",
                {
                    "surface": f"missing credentials or spec for {sym}",
                    "failed": True,
                    "role_tokens": ["ambiguous", "credentials", "permission", "clarify", "user"],
                },
                "docs",
                for_=req,
            )
        else:  # rollback_and_branch
            bad_id = g.add(
                "evidence",
                {
                    "subtype": "symbol",
                    "surface": f"bad_patch_{sym}",
                    "failed": True,
                    "role_tokens": ["regression", "broken", "reverted", lang],
                },
                "code",
                for_=req,
            )
            g.revert(bad_id, reason="regression_rollback")
            miss_id = g.add(
                "miss",
                {
                    "subtype": "error",
                    "surface": f"dead_end regression in {sym}",
                    "failed": True,
                    "role_tokens": ["dead_end", "regression", "conflict", "rollback", "branch"],
                },
                "bash",
                for_=req,
            )

        idx_map = _node_index_map(g)
        samples.append(
            {
                "graph": g,
                "miss_idx": idx_map[miss_id],
                "move_idx": move_idx,
            }
        )
    rng.shuffle(samples)
    return samples


def train_recovery_head(
    organs: SharedJEPAOrgans,
    device: torch.device,
    rng: random.Random,
) -> tuple[RecoveryHead, dict[str, Any]]:
    t0 = time.perf_counter()
    train_data = build_recovery_dataset(640, rng, is_ood=False)
    val_data = build_recovery_dataset(160, rng, is_ood=True)

    with torch.no_grad():
        def _encode_recovery(data: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            pooled_list, miss_list, y_list = [], [], []
            for s in data:
                pg = project_turn_graph(s["graph"], device=device)
                z = organs.encoder(pg)
                mask = pg.live_mask.bool()
                pooled = z[mask].mean(dim=0) if mask.any() else z.mean(dim=0)
                miss_emb = z[s["miss_idx"]]
                pooled_list.append(pooled)
                miss_list.append(miss_emb)
                y_list.append(s["move_idx"])
            return (
                torch.stack(pooled_list, dim=0),
                torch.stack(miss_list, dim=0),
                torch.tensor(y_list, dtype=torch.long, device=device),
            )

        p_train, m_train, y_train = _encode_recovery(train_data)
        p_val, m_val, y_val = _encode_recovery(val_data)

    head = RecoveryHead(d_in=p_train.size(-1), d_hidden=128).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)

    n_train = p_train.size(0)
    final_loss = 0.0
    for _epoch in range(30):
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        for i in range(0, n_train, 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            logits = head(p_train[idx], m_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * idx.numel()
        final_loss = epoch_loss / n_train

    head.eval()
    with torch.no_grad():
        val_logits = head(p_val, m_val)
        acc = float((val_logits.argmax(dim=-1) == y_val).float().mean().item())

    elapsed = time.perf_counter() - t0
    metrics = {
        "params": _count_params(head),
        "train_count": n_train,
        "val_count": p_val.size(0),
        "final_train_loss": round(final_loss, 5),
        "ood_accuracy": round(acc, 4),
        "elapsed_seconds": round(elapsed, 3),
    }
    return head, metrics


def main() -> None:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    rng = random.Random(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    git_sha = _git_commit_sha()

    t_start = time.perf_counter()
    organs = SharedJEPAOrgans().to(device).eval()
    for p in organs.parameters():
        p.requires_grad_(False)

    print(f"Training 4 support heads on {device} ({device_name}) | git={git_sha[:10]}")

    code_head, code_metrics = train_code_head(organs, device, rng)
    print(f"  CodeHead:           OOD joint={code_metrics['ood_joint_accuracy']*100:.2f}% "
          f"(act={code_metrics['ood_action_accuracy']*100:.2f}%, sym={code_metrics['ood_symbol_accuracy']*100:.2f}%) "
          f"| params={code_metrics['params']:,} | {code_metrics['elapsed_seconds']:.2f}s")

    prm_head, prm_metrics = train_prm_head(organs, device, rng)
    print(f"  PRMHead:            OOD acc={prm_metrics['ood_accuracy']*100:.2f}% "
          f"(AUROC={prm_metrics['ood_auroc']:.4f}, Brier={prm_metrics['ood_brier']:.5f}) "
          f"| params={prm_metrics['params']:,} | {prm_metrics['elapsed_seconds']:.2f}s")

    rerank_head, rerank_metrics = train_rerank_head(organs, device, rng)
    print(f"  SemanticRerankHead: OOD top-1={rerank_metrics['ood_top1_accuracy']*100:.2f}% "
          f"| params={rerank_metrics['params']:,} | {rerank_metrics['elapsed_seconds']:.2f}s")

    recovery_head, recovery_metrics = train_recovery_head(organs, device, rng)
    print(f"  RecoveryHead:       OOD acc={recovery_metrics['ood_accuracy']*100:.2f}% "
          f"| params={recovery_metrics['params']:,} | {recovery_metrics['elapsed_seconds']:.2f}s")

    total_elapsed = time.perf_counter() - t_start
    total_head_params = (
        code_metrics["params"]
        + prm_metrics["params"]
        + rerank_metrics["params"]
        + recovery_metrics["params"]
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": organs.encoder.cpu().state_dict(),
            "code_head": code_head.cpu().state_dict(),
            "prm_head": prm_head.cpu().state_dict(),
            "semantic_rerank_head": rerank_head.cpu().state_dict(),
            "recovery_head": recovery_head.cpu().state_dict(),
            "meta": {
                "device": f"{device} ({device_name})",
                "git_commit_sha": git_sha,
                "seed": 42,
            },
        },
        CKPT_PATH,
    )

    record = {
        "device": f"{device} ({device_name})",
        "git_commit_sha": git_sha,
        "total_elapsed_seconds": round(total_elapsed, 3),
        "total_support_head_params": total_head_params,
        "checkpoint_path": str(CKPT_PATH.relative_to(REPO_ROOT)),
        "heads": {
            "CodeHead": code_metrics,
            "PRMHead": prm_metrics,
            "SemanticRerankHead": rerank_metrics,
            "RecoveryHead": recovery_metrics,
        },
    }
    RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved weights -> {CKPT_PATH}")
    print(f"Saved record  -> {RECORD_PATH}")
    print(f"Total support head params: {total_head_params:,} | Total elapsed: {total_elapsed:.2f}s")


if __name__ == "__main__":
    main()
