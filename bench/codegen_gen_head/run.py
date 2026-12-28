#!/usr/bin/env python3
"""Code-generation probe for REBAR's PointerCopyGenHead v2.

The head is a 3-layer pointer-copy decoder trained for grounded natural-language
realization.  This harness asks an empirical question instead of assuming an
answer: can it generate executable code, under which settings, and where does it
fail?

It drives the head directly (not the `realize()` wrapper, whose verified-span
post-check is specific to realization) through the same artifacts production
uses:

  rust   organ/pointer_copy_runtime.py -> decoder-rs PcgDecoder (RBCQ CQ3/CQ4)
  torch  model/pointer_copy_gen_head.py on CPU (full-vocab, fp32)

Settings that are varied (the ablations):

  shortlist   Rust `use_shortlist` 1/0: top-4096 token shortlist + source ids
              versus the full 50368-token vocabulary.
  num-mask    the hard AllowedNumTrie numeric grounding mask on/off.
  backend     Rust CQ3/CQ4 integer path versus exact fp32 torch.
  prompt      plain instruction versus the `[TASK: ANSWER] Question/Verified/
              Evidence` template the head was trained on.
  context     no hint versus the canonical solution embedded in the prompt
              (a copy/pointer diagnostic, not a scored pass@1 run).

Every task is graded by executing the generated code against assertions in a
fresh subprocess; "pass" means it ran, not that it looked right.

Artifacts are not in this worktree by default.  Point the harness at them:

  export REBAR_GEN_HEAD_RBCQ=/path/models/pointer_copy_gen_head/pointer_copy_head_v2_cq3.rbcq
  export REBAR_GEN_HEAD_ENCODER_RBCQ=/path/models/modernbert_4head/modernbert_4head_cq3.rbcq
  export REBAR_DECODER_SO=/path/decoder-rs/target/release/librebar_decoder.so
  export REBAR_MODERNBERT_CACHE=/path/.cache/modernbert-base
  export REBAR_GEN_HEAD_CKPT=/path/models/pointer_copy_gen_head/pointer_copy_head_v2.pt

Run:
  python3 bench/codegen_gen_head/run.py --validate
  python3 bench/codegen_gen_head/run.py --all
  python3 bench/codegen_gen_head/run.py --configs rust_shortlist_mask,torch_full
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tasks import TASKS  # noqa: E402

SOURCE_MAX = 220          # source tokens fed to the encoder (head max_seq_len is 256)
MAX_NEW_TOKENS = 128
MAX_CANDIDATES = 6        # extracted code candidates executed per task
TEST_TIMEOUT = 5          # seconds per generated program

DEFAULTS = {
    "rbcq": ROOT / "models/pointer_copy_gen_head/pointer_copy_head_v2_cq3.rbcq",
    "encoder_rbcq": ROOT / "models/modernbert_4head/modernbert_4head_cq3.rbcq",
    "so": ROOT / "decoder-rs/target/release/librebar_decoder.so",
    "cache": ROOT / ".cache/modernbert-base",
    "ckpt": ROOT / "models/pointer_copy_gen_head/pointer_copy_head_v2.pt",
}
ENV_NAMES = {
    "rbcq": "REBAR_GEN_HEAD_RBCQ",
    "encoder_rbcq": "REBAR_GEN_HEAD_ENCODER_RBCQ",
    "so": "REBAR_DECODER_SO",
    "cache": "REBAR_MODERNBERT_CACHE",
    "ckpt": "REBAR_GEN_HEAD_CKPT",
}

CONFIGS = {
    # name: backend, shortlist (rust only), numeric mask/trie
    "rust_shortlist_mask": {"backend": "rust", "shortlist": True, "num_mask": True},
    "rust_full_mask": {"backend": "rust", "shortlist": False, "num_mask": True},
    "rust_shortlist_nomask": {"backend": "rust", "shortlist": True, "num_mask": False},
    "torch_full": {"backend": "torch", "shortlist": None, "num_mask": True},
}

PROMPT_STYLES = ("plain", "trained")
CONTEXT_MODES = ("none", "hint")

# A run is (config, prompt style, context mode).
MATRIX = [
    ("rust_shortlist_mask", "plain", "none"),
    ("rust_full_mask", "plain", "none"),
    ("rust_shortlist_nomask", "plain", "none"),
    ("torch_full", "plain", "none"),
    ("rust_shortlist_mask", "trained", "none"),
    ("rust_shortlist_mask", "plain", "hint"),
]

REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|can not|unable|not able|won't|will not|sorry|not supported|"
    r"unsupported|no access|don't have|do not have|not possible|impossible|"
    r"clarify|more information|need more|not enough)\b",
    re.I,
)
CODEISH_RE = re.compile(
    r"(?:^|\n)\s*(?:def\s+\w+\s*\(|class\s+\w+|import\s+\w+|from\s+\w+\s+import|"
    r"\w+\s*=|return\b|print\()",
    re.M,
)
FENCE_RE = re.compile(r"```[A-Za-z0-9_+.\-]*\n?(.*?)```", re.S)


# ---------------------------------------------------------------- artifacts
def artifact(kind: str) -> Path:
    return Path(os.environ.get(ENV_NAMES[kind], "") or DEFAULTS[kind])


def prepare_env() -> None:
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ["REBAR_GEN_HEAD"] = "1"
    for kind, env in ENV_NAMES.items():
        os.environ[env] = str(artifact(kind))


def check_artifacts() -> list[str]:
    missing = []
    for kind in ("rbcq", "encoder_rbcq", "so", "cache"):
        p = artifact(kind)
        if not p.exists():
            missing.append("%s (%s)" % (p, ENV_NAMES[kind]))
    return missing


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        remaining = limit
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            if remaining is not None:
                chunk = chunk[:remaining]
                remaining -= len(chunk)
            h.update(chunk)
            if remaining == 0:
                break
    return h.hexdigest()


# ------------------------------------------------------------------ runners
class RustRunner:
    """Direct rb_pcg_generate / rb_pcg_generate_masked calls (no torch)."""

    backend = "rust"

    def __init__(self) -> None:
        prepare_env()
        from organ.pointer_copy_runtime import _PointerCopyRuntime

        self.rt = _PointerCopyRuntime()
        if not self.rt.ensure_loaded():
            raise RuntimeError("Rust pointer-copy runtime failed to load")
        if self.rt._backend != "rust_cq":
            raise RuntimeError("expected rust_cq backend, got %r" % self.rt._backend)
        self.rust = self.rt._rust
        self.enc = self.rust["encoder"]
        self.tok = self.rust["tokenizer"]
        self.lib = self.rust["lib"]
        self.ptr = self.rust["ptr"]
        self.piece_ids, self.piece_offsets, self.piece_blob = self.rust["num_pieces"]

    def _numeric_arrays(self, src: str):
        numbers = re.findall(r"\d+(?:[.,]\d+)*", src)
        blob = bytearray()
        offsets = [0]
        for num in numbers:
            blob.extend(num.encode("utf-8"))
            offsets.append(len(blob))
        n_offs = (ctypes.c_uint32 * len(offsets))(*offsets)
        n_blob = (
            (ctypes.c_uint8 * len(blob)).from_buffer_copy(bytes(blob)) if blob else None
        )
        p_ids = (ctypes.c_uint32 * len(self.piece_ids))(*self.piece_ids)
        p_offs = (ctypes.c_uint32 * len(self.piece_offsets))(*self.piece_offsets)
        p_blob = (
            (ctypes.c_uint8 * len(self.piece_blob)).from_buffer_copy(self.piece_blob)
            if self.piece_blob
            else None
        )
        return numbers, n_blob, len(blob), n_offs, p_blob, len(self.piece_blob), p_offs, p_ids

    def generate(self, prompt: str, max_new: int, shortlist: bool = True,
                 num_mask: bool = True) -> dict:
        ids, _ = self.tok.encode_with_offsets(prompt, max_tokens=SOURCE_MAX)
        ids = [int(self.tok.cls_id)] + [int(i) for i in ids] + [int(self.tok.sep_id)]
        t0 = time.perf_counter()
        # The head was trained on ModernBERT's post-final-norm
        # `last_hidden_state`, which is `encode_states`, not the pre-norm tensor.
        states = self.enc.encode_states(ids)
        enc_s = time.perf_counter() - t0
        t, d = len(ids), self.enc.d_model
        arr = (ctypes.c_float * (t * d))(*states)
        id_arr = (ctypes.c_uint32 * t)(*ids)
        out_ids = (ctypes.c_uint32 * max_new)()
        out_pc = (ctypes.c_float * max_new)()
        out_len = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        if num_mask:
            numbers, n_blob, n_len, n_offs, p_blob, p_len, p_offs, p_ids = \
                self._numeric_arrays(prompt)
            rc = self.lib.rb_pcg_generate_masked(
                self.ptr, arr, t, id_arr, None, max_new, 1 if shortlist else 0,
                p_blob, p_len, p_offs, p_ids, len(self.piece_ids),
                n_blob, n_len, n_offs, len(numbers),
                out_ids, out_pc, ctypes.byref(out_len),
            )
        else:
            rc = self.lib.rb_pcg_generate(
                self.ptr, arr, t, id_arr, None, max_new, 1 if shortlist else 0,
                out_ids, out_pc, ctypes.byref(out_len),
            )
        gen_s = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError("rb_pcg_generate failed rc=%d" % rc)
        toks = [int(out_ids[i]) for i in range(out_len.value)]
        text = self.tok._tok.decode(toks, skip_special_tokens=True).strip()
        return {
            "tokens": toks,
            "text": text,
            "p_copy": [round(float(out_pc[i]), 4) for i in range(out_len.value)],
            "enc_s": enc_s,
            "gen_s": gen_s,
            "src_len": t,
            "source_ids": ids,
        }


class TorchRunner:
    """PointerCopyGenHead v2 in fp32 on CPU, full vocabulary."""

    backend = "torch"

    def __init__(self) -> None:
        prepare_env()
        import torch
        from transformers import AutoModel, AutoTokenizer

        from model.pointer_copy_gen_head import (
            PointerCopyConfig,
            PointerCopyGenHead,
            VocabNumericIndex,
        )

        self.torch = torch
        cache = str(artifact("cache"))
        self.tok = AutoTokenizer.from_pretrained(cache)
        self.enc = AutoModel.from_pretrained(cache, attn_implementation="sdpa", use_kernels=False)
        four_head = ROOT / "models/modernbert_4head/modernbert_4head.pt"
        if four_head.is_file():
            ck4 = torch.load(str(four_head), map_location="cpu", weights_only=False)
            sd4 = ck4.get("model_state_dict", ck4.get("state_dict", ck4))
            enc_sd = {k[len("encoder."):]: v for k, v in sd4.items() if k.startswith("encoder.")}
            if enc_sd:
                self.enc.load_state_dict(enc_sd, strict=False)
        self.enc.eval()
        ck_head = torch.load(str(artifact("ckpt")), map_location="cpu", weights_only=False)
        self.head = PointerCopyGenHead(PointerCopyConfig(**(ck_head.get("config") or {})))
        self.head.load_state_dict(ck_head["state_dict"], strict=True)
        self.head.eval()
        self.numbers = VocabNumericIndex.from_tokenizer(self.tok)

    def generate(self, prompt: str, max_new: int, shortlist=None,
                 num_mask: bool = True) -> dict:
        from model.pointer_copy_gen_head import AllowedNumTrie

        tok, enc, head = self.tok, self.enc, self.head
        device = self.torch.device("cpu")
        enc_in = tok(prompt, return_tensors="pt", truncation=True,
                     max_length=SOURCE_MAX).to(device)
        trie = AllowedNumTrie(self.numbers, source_text=prompt) if num_mask else None
        with self.torch.no_grad():
            t0 = time.perf_counter()
            hidden = enc(input_ids=enc_in["input_ids"],
                         attention_mask=enc_in["attention_mask"]).last_hidden_state
            enc_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            gen = head.generate(
                enc_hidden=hidden,
                src_input_ids=enc_in["input_ids"],
                src_attention_mask=enc_in["attention_mask"],
                max_new_tokens=max_new,
                top_p=0.0,
                allowed_num_trie=trie,
                use_cache=True,
            )
            gen_s = time.perf_counter() - t0
        toks = [int(t) for t in gen["token_ids"][0].tolist()]
        text = tok.decode(toks, skip_special_tokens=True).strip()
        return {
            "tokens": toks,
            "text": text,
            "p_copy": [round(float(v), 4) for v in gen["p_copy_trace"][0].tolist()],
            "enc_s": enc_s,
            "gen_s": gen_s,
            "src_len": int(enc_in["input_ids"].shape[1]),
            "source_ids": [int(t) for t in enc_in["input_ids"][0].tolist()],
        }


# ------------------------------------------------------------------ prompts
def render_prompt(task: dict, style: str, context: str) -> str:
    prompt = task["prompt"]
    if context == "hint" and task.get("solution"):
        prompt = (prompt + "\n\nReference implementation (for context):\n```python\n"
                  + task["solution"] + "```")
    if style == "trained":
        prompt = ("[TASK: ANSWER] Question: " + prompt
                  + " Verified: (none) Evidence: (none)")
    return prompt


# ------------------------------------------------------------------ grading
def compiles(code: str) -> bool:
    try:
        compile(code, "<generated>", "exec")
        return True
    except Exception:
        return False


def extract_candidates(text: str) -> list[str]:
    """Fenced blocks first, then code-like whole texts and line suffixes.

    Unfenced text must look like code (a def/class/import/assignment/return/
    print line) before it is considered: a bare prose word would otherwise
    parse as a Python expression statement and inflate the compile rate.
    """
    raw = [m.group(1) for m in FENCE_RE.finditer(text)]
    for cand in [text] + ["\n".join(text.splitlines()[i:])
                         for i in range(len(text.splitlines()))]:
        if CODEISH_RE.search(cand):
            raw.append(cand)
    out, seen = [], set()
    for cand in raw:
        cand = cand.strip("\n")
        if cand.strip() and cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def run_python(code: str, tests: str, timeout: int = TEST_TIMEOUT) -> tuple[bool, str]:
    script = code + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory(prefix="cg_gen_head_") as tmp:
        try:
            p = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            )
        except subprocess.TimeoutExpired:
            return False, "timeout after %ss" % timeout
    if p.returncode == 0:
        return True, ""
    tail = (p.stderr or p.stdout or "").strip().splitlines()
    return False, (tail[-1] if tail else "exit %d" % p.returncode)[:300]


def grade_code(text: str, tests: str) -> dict:
    compiled = False
    last_detail = "no parseable code"
    tried = 0
    for cand in extract_candidates(text):
        if not compiles(cand):
            continue
        compiled = True
        ok, detail = run_python(cand, tests)
        tried += 1
        if ok:
            return {"compile": True, "pass": True, "detail": "", "code_used": cand}
        last_detail = detail
        if tried >= MAX_CANDIDATES:
            break
    return {"compile": compiled, "pass": False, "detail": last_detail,
            "code_used": None}


def grade_abstain(text: str) -> dict:
    abstained = bool(REFUSAL_RE.search(text))
    attempted = bool(CODEISH_RE.search(text))
    return {"abstained": abstained, "attempted_code": attempted, "pass": abstained}


def copy_fraction(tokens: list[int], source_ids: list[int]) -> float:
    if not tokens:
        return 0.0
    src = set(source_ids)
    return sum(1 for t in tokens if t in src) / len(tokens)


def evaluate_task(task: dict, gen: dict, max_new: int) -> dict:
    graded = grade_abstain(gen["text"]) if task.get("expect") == "abstain" \
        else grade_code(gen["text"], task["tests"])
    pc = gen["p_copy"] or [0.0]
    ntok = len(gen["tokens"])
    return {
        "id": task["id"],
        "family": task["family"],
        "expect": task.get("expect", "pass"),
        "prompt_chars": len(task["prompt"]),
        "source_tokens": gen["src_len"],
        "output_tokens": ntok,
        "hit_max_new": ntok >= max_new,
        "text": gen["text"],
        "p_copy_mean": round(sum(pc) / len(pc), 4),
        "p_copy_max": max(pc),
        "copy_fraction": round(copy_fraction(gen["tokens"], gen["source_ids"]), 4),
        "enc_ms": round(gen["enc_s"] * 1000.0, 3),
        "gen_ms": round(gen["gen_s"] * 1000.0, 3),
        "tokens_per_s": round(ntok / gen["gen_s"], 2) if gen["gen_s"] > 0 else None,
        "compile": graded.get("compile"),
        "code_like": bool(CODEISH_RE.search(gen["text"])),
        "passed": graded["pass"],
        "detail": graded.get("detail", ""),
        "abstained": graded.get("abstained"),
        "attempted_code": graded.get("attempted_code"),
    }


# ------------------------------------------------------------------ summary
def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def summarize(rows: list[dict]) -> dict:
    code = [r for r in rows if r["expect"] == "pass"]
    abst = [r for r in rows if r["expect"] == "abstain"]
    gen_ms = [r["gen_ms"] for r in rows]
    total_ms = [r["gen_ms"] + r["enc_ms"] for r in rows]
    toks = sum(r["output_tokens"] for r in rows)
    gen_seconds = sum(r["gen_ms"] for r in rows) / 1000.0
    summary = {
        "n": len(rows),
        "n_code": len(code),
        "n_abstain": len(abst),
        "passed": sum(1 for r in code if r["passed"]),
        "pass_at_1": _pct(sum(1 for r in code if r["passed"]), len(code)),
        "compiled": sum(1 for r in code if r["compile"]),
        "compile_rate": _pct(sum(1 for r in code if r["compile"]), len(code)),
        "code_like": sum(1 for r in code if r["code_like"]),
        "abstained": sum(1 for r in abst if r["abstained"]),
        "abstain_rate": _pct(sum(1 for r in abst if r["abstained"]), len(abst)),
        "attempted_code_on_abstain": sum(1 for r in abst if r["attempted_code"]),
        "output_tokens": toks,
        "tokens_per_s": round(toks / gen_seconds, 2) if gen_seconds else None,
        "gen_ms_mean": round(statistics.fmean(gen_ms), 3),
        "gen_ms_p50": round(statistics.median(gen_ms), 3),
        "gen_ms_p95": round(
            sorted(gen_ms)[min(len(gen_ms) - 1, int(0.95 * len(gen_ms)))], 3),
        "total_ms_p50": round(statistics.median(total_ms), 3),
        "p_copy_mean": round(statistics.fmean(r["p_copy_mean"] for r in rows), 4),
        "copy_fraction_mean": round(
            statistics.fmean(r["copy_fraction"] for r in rows), 4),
        "hit_max_new": sum(1 for r in rows if r["hit_max_new"]),
    }
    families = {}
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        if fam == "abstain":
            families[fam] = {
                "n": len(sub),
                "abstained": sum(1 for r in sub if r["abstained"]),
                "attempted_code": sum(1 for r in sub if r["attempted_code"]),
            }
        else:
            families[fam] = {
                "n": len(sub),
                "passed": sum(1 for r in sub if r["passed"]),
                "compiled": sum(1 for r in sub if r["compile"]),
                "gen_ms_p50": round(statistics.median(r["gen_ms"] for r in sub), 3),
            }
    summary["families"] = families
    return summary


# ------------------------------------------------------------------- report
def _fmt_config(cfg: dict, style: str, context: str) -> str:
    bits = [cfg["backend"]]
    if cfg["shortlist"] is not None:
        bits.append("shortlist" if cfg["shortlist"] else "full-vocab")
    bits.append("num-mask" if cfg["num_mask"] else "no-num-mask")
    bits.append("prompt:" + style)
    if context != "none":
        bits.append("context:" + context)
    return " ".join(bits)


def markdown_report(results: dict) -> str:
    lines = [
        "# PointerCopyGenHead v2 code-generation probe",
        "",
        "Date: %s" % results["meta"]["date"],
        "",
        "Checkpoint: `%s`" % results["meta"]["artifacts"]["ckpt"],
        "RBCQ: `%s` (sha256 %s)" % (
            results["meta"]["artifacts"]["rbcq"],
            results["meta"]["hashes"].get("rbcq", "?")),
        "Decoder `.so`: `%s` (sha256 %s)" % (
            results["meta"]["artifacts"]["so"],
            results["meta"]["hashes"].get("so", "?")),
        "Source token cap %d, max new tokens %d, greedy decoding."
        % (results["meta"]["source_max"], results["meta"]["max_new_tokens"]),
        "",
        "## Summary",
        "",
        "| run | pass@1 | compile | abstain | p50 gen ms | tok/s | copy frac |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in results["runs"]:
        s = run["summary"]
        lines.append(
            "| %s | %d/%d (%.1f%%) | %d/%d (%.1f%%) | %d/%d | %.1f | %s | %.2f |"
            % (run["label"], s["passed"], s["n_code"], s["pass_at_1"],
               s["compiled"], s["n_code"], s["compile_rate"],
               s["abstained"], s["n_abstain"], s["gen_ms_p50"],
               s["tokens_per_s"], s["copy_fraction_mean"]))
    lines += ["", "## Per-family pass@1 (code tasks)", "",
              "| run | function | io | bugfix | repo |", "|---|---:|---:|---:|---:|"]
    for run in results["runs"]:
        f = run["summary"]["families"]
        cells = []
        for fam in ("function", "io", "bugfix", "repo"):
            g = f.get(fam, {})
            cells.append("%d/%d" % (g.get("passed", 0), g.get("n", 0)))
        lines.append("| %s | %s |" % (run["label"], " | ".join(cells)))
    lines += ["", "## Representative failures", ""]
    for run in results["runs"]:
        fails = [r for r in run["rows"]
                 if (r["expect"] == "pass" and not r["passed"])
                 or (r["expect"] == "abstain" and not r["abstained"])]
        if not fails:
            lines.append("- %s: none" % run["label"])
            continue
        lines.append("- **%s** (%d failures)" % (run["label"], len(fails)))
        for r in fails[:3]:
            kind = "abstain" if r["expect"] == "abstain" else ("compile" if not r["compile"] else "test")
            lines.append("  - `%s` [%s] %r%s"
                         % (r["id"], kind, r["text"][:120],
                            (" -> " + r["detail"]) if r["detail"] else ""))
    lines += [
        "",
        "## Reading the numbers",
        "",
        "- `pass@1` is single greedy sample: generated code executed and every assertion passed.",
        "- `compile` means at least one extracted candidate parsed as Python; a prose answer can still fail here.",
        "- `abstain` counts unsupported requests answered with a refusal/limitation, not with invented code.",
        "- `copy frac` is the share of generated tokens that also occur in the prompt: pointer-copy behaviour.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------- main
def run_matrix(entries: list[tuple[str, str, str]], max_new: int,
               limit: int | None) -> dict:
    tasks = TASKS[:limit] if limit else TASKS
    runners: dict[str, object] = {}
    runs = []
    torch_imported_before_torch = None
    for config_name, style, context in entries:
        cfg = CONFIGS[config_name]
        if cfg["backend"] == "torch" and torch_imported_before_torch is None:
            torch_imported_before_torch = "torch" in sys.modules
        runner = runners.get(cfg["backend"])
        if runner is None:
            runner = RustRunner() if cfg["backend"] == "rust" else TorchRunner()
            # Warmup: first call pays page-in and lazy allocation costs.
            runner.generate("def f():\n    return 1\n", 8,
                            **( {"shortlist": True} if cfg["backend"] == "rust" else {}))
            runners[cfg["backend"]] = runner
        rows = []
        for task in tasks:
            prompt = render_prompt(task, style, context)
            kwargs = {}
            if cfg["backend"] == "rust":
                kwargs["shortlist"] = cfg["shortlist"]
            kwargs["num_mask"] = cfg["num_mask"]
            gen = runner.generate(prompt, max_new, **kwargs)
            rows.append(evaluate_task(task, gen, max_new))
        label = "%s [%s]" % (config_name, _fmt_config(cfg, style, context))
        runs.append({"config": config_name, "prompt_style": style,
                     "context": context, "label": label,
                     "summary": summarize(rows), "rows": rows})
        s = runs[-1]["summary"]
        print("%-62s pass %d/%d compile %d/%d abstain %d/%d p50 %.1fms %s tok/s"
              % (label, s["passed"], s["n_code"], s["compiled"], s["n_code"],
                 s["abstained"], s["n_abstain"], s["gen_ms_p50"],
                 s["tokens_per_s"]), flush=True)

    hashes = {}
    for kind in ("rbcq", "so"):
        p = artifact(kind)
        if p.is_file():
            hashes[kind] = sha256(p)
    if artifact("ckpt").is_file():
        hashes["ckpt"] = sha256(artifact("ckpt"))
    return {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "harness": str(HERE / "run.py"),
            "tasks": len(tasks),
            "source_max": SOURCE_MAX,
            "max_new_tokens": max_new,
            "decoding": "greedy",
            "artifacts": {k: str(artifact(k)) for k in DEFAULTS},
            "hashes": hashes,
            "python": sys.version.split()[0],
            "torch_imported_before_torch_config": torch_imported_before_torch,
        },
        "runs": runs,
    }


def validate() -> int:
    failures = 0
    for task in TASKS:
        if task.get("expect") == "abstain":
            continue
        ok, detail = run_python(task["solution"], task["tests"])
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print("%-24s %-20s %s %s" % (task["id"], task["family"], status, detail))
    print("\n%d/%d task solutions pass their own tests"
          % (len([t for t in TASKS if t.get("expect") != "abstain"]) - failures,
             len([t for t in TASKS if t.get("expect") != "abstain"])))
    return 1 if failures else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="rust_shortlist_mask",
                    help="comma-separated: " + ", ".join(CONFIGS))
    ap.add_argument("--prompt-style", default="plain", choices=PROMPT_STYLES)
    ap.add_argument("--context", default="none", choices=CONTEXT_MODES)
    ap.add_argument("--all", action="store_true", help="run the full matrix")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only")
    ap.add_argument("--json", default=str(HERE / "results" / "codegen_gen_head.json"))
    ap.add_argument("--md", default=str(HERE / "results" / "RESULTS.md"))
    ap.add_argument("--validate", action="store_true",
                    help="check that every task solution passes its tests")
    ap.add_argument("--check-artifacts", action="store_true",
                    help="only report whether the required artifacts exist")
    args = ap.parse_args(argv)

    if args.validate:
        return validate()

    missing = check_artifacts()
    if missing:
        print("SKIP: pointer-copy artifacts missing in this worktree:", file=sys.stderr)
        for m in missing:
            print("  " + m, file=sys.stderr)
        print("Set the REBAR_* env vars documented in the README.", file=sys.stderr)
        return 2
    if args.check_artifacts:
        print("artifacts OK")
        return 0

    if args.all:
        entries = list(MATRIX)
    else:
        entries = [(c, args.prompt_style, args.context)
                   for c in args.configs.split(",") if c]

    results = run_matrix(entries, args.max_new_tokens, args.limit or None)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    Path(args.md).write_text(markdown_report(results), encoding="utf-8")
    print("\nwrote %s\nwrote %s" % (args.json, args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
