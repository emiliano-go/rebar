"""Autoregressive non-generative multi-tool pipeline planner.

The encoder is a frozen ModernBERT over the request plus candidate tool
schemas.  A small trainable head emits an ordered call pipeline with
dependency edges: at each step it selects one tool or END, and predicts which
earlier steps feed that tool.  No free-form language is generated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from model.function_planner import encode_planner_example


@dataclass
class PipelineConfig:
    encoder_path: str = ".cache/modernbert-base"
    max_steps: int = 4
    max_tools: int = 10
    max_length: int = 768
    include_param_desc: bool = False
    max_query_tokens: int = 0
    unfreeze_encoder: bool = False
    hidden: int = 384
    dropout: float = 0.1


def _masked_mean(x, mask):
    w = mask.to(x.dtype).unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


class PipelinePlanner(nn.Module):
    def __init__(self, cfg: PipelineConfig | None = None):
        super().__init__()
        self.cfg = cfg or PipelineConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.encoder_path)
        self.encoder = AutoModel.from_pretrained(self.cfg.encoder_path)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        h = int(self.encoder.config.hidden_size)
        self.hidden = h
        self.query_proj = nn.Linear(h, h)
        self.tool_proj = nn.Linear(h, h)
        self.state_cell = nn.GRUCell(h, h)
        self.step_proj = nn.Sequential(
            nn.Linear(2 * h, self.cfg.hidden), nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden, self.cfg.hidden))
        self.tool_key = nn.Linear(self.cfg.hidden, h, bias=False)
        self.dep_query = nn.Linear(self.cfg.hidden, h, bias=False)
        self.end_head = nn.Linear(self.cfg.hidden, 1)
        self.register_buffer("_zero", torch.zeros(1))
        self.encoder_trainable = False

    def unfreeze_last_layers(self, n=2):
        layers = getattr(self.encoder, "layers", None)
        if layers is None:
            layers = getattr(getattr(self.encoder, "model", None),
                             "layers", None)
        if layers is None:
            return 0
        count = 0
        for layer in list(layers)[-max(0, int(n)):]:
            for p in layer.parameters():
                p.requires_grad = True
            count += 1
        self.encoder_trainable = count > 0
        self.encoder.eval()
        return count

    def train(self, mode=True):
        super().train(mode)
        # A frozen encoder must stay in eval mode; otherwise its dropout
        # makes policy rollouts and log-probabilities stochastic noise.
        if not getattr(self, "encoder_trainable", False):
            self.encoder.eval()
        return self

    # ------------------------------------------------------------------
    # input encoding
    # ------------------------------------------------------------------
    def _pad(self, items, pad_id=0):
        max_len = max(x.shape[0] for x in items)
        out = []
        for x in items:
            pad = max_len - x.shape[0]
            if pad:
                x = torch.cat([x, x.new_full((pad,), pad_id)])
            out.append(x)
        return torch.stack(out)

    def encode_rows(self, rows, device="cpu"):
        """Encode a list of {query, functions} rows into planner tensors."""
        examples = [
            encode_planner_example(
                self.tokenizer, str(row.get("query") or ""),
                row.get("functions") or [],
                max_length=self.cfg.max_length,
                max_tools=self.cfg.max_tools,
                max_params=10,
                include_param_desc=self.cfg.include_param_desc,
                max_query_tokens=self.cfg.max_query_tokens or None)
            for row in rows]
        ids = self._pad([e["input_ids"] for e in examples],
                        pad_id=self.tokenizer.pad_token_id or 0).to(device)
        attn = self._pad([e["attention_mask"] for e in examples]).to(device)
        qmask = self._pad([e["query_mask"].long() for e in examples]).to(device)
        max_len = ids.shape[1]
        tm_list = []
        max_tools = max(e["tool_mask"].shape[0] for e in examples)
        for e in examples:
            tm = e["tool_mask"]
            pad = max_len - tm.shape[1]
            if pad:
                tm = torch.cat([tm, tm.new_zeros((tm.shape[0], pad))], 1)
            if tm.shape[0] < max_tools:
                tm = torch.cat([tm, tm.new_zeros(
                    (max_tools - tm.shape[0], max_len))], 0)
            tm_list.append(tm)
        tmask = torch.stack(tm_list).to(device)
        meta = [e["meta"]["tools"] for e in examples]
        return {"input_ids": ids, "attention_mask": attn,
                "query_mask": qmask, "tool_mask": tmask, "meta": meta}

    def _encode_hidden(self, batch):
        if getattr(self, "encoder_trainable", False):
            out = self.encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]).last_hidden_state
        else:
            with torch.no_grad():
                out = self.encoder(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]).last_hidden_state
        q = _masked_mean(out, batch["query_mask"]).float()
        # token-mask einsum: [B,T,S] x [B,S,H] -> [B,T,H]
        tm = batch["tool_mask"].float()
        denom = tm.sum(-1).clamp(min=1.0).unsqueeze(-1)
        tools = torch.einsum("bts,bsh->bth", tm, out.float()) / denom
        return q, tools

    # ------------------------------------------------------------------
    # step computation
    # ------------------------------------------------------------------
    def _step_logits(self, q, tools, state, prev_reprs, used=None):
        step = self.step_proj(torch.cat([q, state], -1))
        tkey = self.tool_key(step)
        tool_logits = torch.einsum("btd,btd->bt", tkey.unsqueeze(1),
                                   tools) / math.sqrt(self.hidden)
        # Repeated tools are legal when arguments differ (e.g. two cd calls
        # or two get_zipcode calls).  Do not mask used tools.
        end_logit = self.end_head(step)
        logits = torch.cat([tool_logits, end_logit], -1)
        dep_logits = []
        if prev_reprs:
            dq = self.dep_query(step)
            for pr in prev_reprs:
                dep_logits.append((dq * pr).sum(-1) / math.sqrt(self.hidden))
        return logits, (torch.stack(dep_logits, -1) if dep_logits else
                         logits.new_zeros((logits.shape[0], 0)))

    def _tool_repr(self, tools, idx):
        b, t, h = tools.shape
        valid = (idx >= 0) & (idx < t)
        safe = idx.clamp(0, max(0, t - 1)).long()
        gathered = tools[torch.arange(b, device=tools.device), safe]
        return gathered * valid.unsqueeze(-1).to(gathered.dtype)

    def forward_teacher(self, rows, plans, device="cpu"):
        """Teacher-forced output for supervised training/evaluation."""
        batch = self.encode_rows(rows, device=device)
        with torch.no_grad():
            q, tools = self._encode_hidden(batch)
        B = q.shape[0]
        T = tools.shape[1]
        S = self.cfg.max_steps
        targets = q.new_full((B, S), T, dtype=torch.long)
        target_mask = torch.zeros((B, S), dtype=torch.bool, device=q.device)
        dep_target = torch.zeros((B, S, S), dtype=q.dtype, device=q.device)
        dep_mask = torch.zeros((B, S, S), dtype=torch.bool, device=q.device)
        for b, plan in enumerate(plans):
            names = [str(c.get("tool")) for c in plan[:S]]
            offered = [str(fn.get("name")) for fn in batch["meta"][b]]
            mapping = {name: i for i, name in enumerate(offered)}
            n = min(len(names), S)
            for c in range(n):
                targets[b, c] = mapping.get(names[c], T)
                target_mask[b, c] = True
                for dep in plan[c].get("deps") or []:
                    try:
                        dep = int(dep)
                    except Exception:
                        continue
                    if 0 <= dep < c:
                        dep_target[b, c, dep] = 1.0
                        dep_mask[b, c, dep] = True
            if n < S:
                targets[b, n] = T
                target_mask[b, n] = True
        state = self.query_proj(q)
        prev_reprs = []
        prev_idx = []
        out_tool, out_dep, out_dep_mask = [], [], []
        for c in range(S):
            logits, dep_logits = self._step_logits(q, tools, state, prev_reprs,
                                                   used=None)
            out_tool.append(logits)
            out_dep.append(dep_logits)
            # Deps are only valid for this step when the step is a real call.
            out_dep_mask.append(target_mask[:, c].unsqueeze(-1) &
                                torch.arange(c, device=q.device).unsqueeze(0)
                                .expand(B, c).ge(0))
            prev_idx.append(targets[:, c].clamp(max=T - 1))
            tr = self._tool_repr(tools, targets[:, c])
            tr = tr * (targets[:, c] < T).unsqueeze(-1).to(tr.dtype)
            prev_reprs.append(tr)
            state = self.state_cell(tr, state)
        # Stack dep logits into [B,S,S] with zeros for absent slots.
        dep = q.new_zeros((B, S, S))
        for c, dl in enumerate(out_dep):
            if c:
                dep[:, c, :c] = dl
        return {"tool_logits": torch.stack(out_tool, 1),
                "dep_logits": dep, "targets": targets,
                "target_mask": target_mask, "dep_target": dep_target,
                "dep_mask": dep_mask, "batch": batch}

    def sample_plans(self, rows, device="cpu", sample=True,
                     temperature=1.0, group=1):
        """Sample call graphs; returns list of {calls, deps, logprob}."""
        rows = list(rows)
        if group > 1:
            rows = [r for r in rows for _ in range(group)]
        batch = self.encode_rows(rows, device=device)
        q, tools = self._encode_hidden(batch)
        B = q.shape[0]
        T = tools.shape[1]
        S = self.cfg.max_steps
        state = self.query_proj(q)
        prev_reprs = []
        prev_idx = []
        calls = [[] for _ in range(B)]
        deps = [[] for _ in range(B)]
        logprob = q.new_zeros(B)
        entropy = q.new_zeros(B)
        alive = torch.ones(B, dtype=torch.bool, device=q.device)
        for c in range(S):
            logits, dep_logits = self._step_logits(q, tools, state, prev_reprs,
                                                   used=None)
            # End index T is the no-more-call action.
            probs = torch.softmax(logits / max(1e-6, temperature), -1)
            tool_ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
            if sample:
                pick = torch.multinomial(probs, 1).squeeze(-1)
            else:
                pick = logits.argmax(-1)
            lp = torch.log(probs.gather(1, pick.unsqueeze(-1)).clamp(
                min=1e-12)).squeeze(-1)
            # dependency Bernoulli log-probs for previous steps
            for b in range(B):
                if not bool(alive[b]):
                    continue
                row_lp = lp[b]
                row_ent = tool_ent[b]
                idx = int(pick[b].item())
                if idx >= T:
                    alive[b] = False
                    continue
                name = str(batch["meta"][b][idx].get("name"))
                chosen = []
                for j in range(c):
                    if not alive[b]:
                        break
                    dl = dep_logits[b, j]
                    p = torch.sigmoid(dl / max(1e-6, temperature))
                    row_ent = row_ent - (p * p.clamp_min(1e-12).log()
                                         + (1 - p) * (1 - p).clamp_min(1e-12).log())
                    take = bool((torch.rand_like(p) < p).item()) if sample else bool(p >= 0.5)
                    if sample:
                        row_lp = row_lp + (torch.log(
                            p if take else (1 - p)).clamp(min=1e-12))
                    if take:
                        chosen.append(j)
                calls[b].append(name)
                deps[b].append(chosen)
                logprob[b] = logprob[b] + row_lp
                entropy[b] = entropy[b] + row_ent
            idx = pick.clamp(max=T - 1)
            tr = self._tool_repr(tools, idx)
            tr = tr * (pick < T).unsqueeze(-1).to(tr.dtype)
            prev_reprs.append(tr)
            state = self.state_cell(tr, state)
        out = []
        for b in range(B):
            out.append({"calls": calls[b], "deps": deps[b],
                        "logprob": logprob[b],
                        "entropy": entropy[b],
                        "tools": batch["meta"][b]})
        return out
