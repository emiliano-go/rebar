#!/usr/bin/env python3
"""Build papers-read.md from harvested metadata plus the depth actually reached.

Depth is explicit: ids in FULL were read as full-text digests, ABSTRACT as
abstract only, everything else was triaged from title/date/category metadata.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "..", "..", "..", "research", "findings", "2026-12", "super-transformers", "papers-read.md")

FULL = {
    "2610.12495": "byte-level multimodal foundation model, tiny-scale convergence",
    "2611.13607": "byteifying a 27B hybrid-attention LLM",
    "2610.05978": "byte LMs: scaling, emergent abstractions, information allocation",
    "2603.03583": "ByteFlow adaptive byte compression",
    "2605.09630": "scratchpad patching, patch lag",
    "2608.15454": "dynamic multi-byte prediction (LCA-MBP)",
    "2609.00463": "toppling the hierarchy in byte-level LM",
    "2608.27658": "byte-level chunking for low-resource transfer",
    "2602.01007": "distilling token-trained models into byte-level models",
    "2604.27263": "decoupling subword benefits via byte-level simulation",
    "2609.29397": "ternary LMs at 60K params, baseline shape dominates",
    "2608.06398": "EntropyMoE, entropy-aware routing for byte patches",
    "2606.07414": "sparsely gated tiny linear experts (sgatlin)",
    "2611.12240": "prune vs merge for MoE compression",
    "1701.06538": "sparsely-gated MoE (foundational)",
    "2608.11805": "hybrid gated attention",
    "2608.30695": "liquid gated attention",
    "2611.20403": "attention sinks as spectral spikes",
    "2612.26243": "multi-head signed-palette linear attention",
    "2610.39223": "layer-wise RoPE allocation",
    "2612.27635": "RoPE shift invariance under key quantization",
    "2612.21548": "attention spoils recurrence",
    "2612.13575": "per-layer n-gram embeddings (N-gram PLE)",
    "2612.24932": "looped delta n-gram memory",
    "2612.00773": "PheromoneLM fixed-state memory",
    "2612.11533": "LoopMax speculative decoding for looped transformers",
    "2612.21533": "SinkRound, learned sink rounding",
    "2608.16671": "LM head gradient bottleneck, causal test",
    "2611.32782": "layer-wise FFN intrinsic dimensionality",
    "2604.21999": "Universal Transformers need memory",
    "2604.25930": "associative-state Universal Transformers",
    "2608.31067": "Universal Transformers for circuit computations",
    "2610.22796": "causal latent workspaces for looped transformers",
    "2611.03998": "Dory1.0-4B looped normalized GPT",
    "2604.07466": "cross-tokenizer distillation via byte interface",
    "2607.02800": "induction heads interpolate n-grams",
    "2612.13771": "async attention",
    "2610.05238": "Law of DeepSeek (policy; off-topic, read to classify)",
}
ABSTRACT = {
    "2611.40623": "length extrapolation (abstract only; HTML unavailable)",
}


def main():
    with open(os.path.join(DATA, "papers.json")) as fh:
        papers = json.load(fh)
    rows = []
    for p in papers:
        pid = p["id"]
        if pid in FULL:
            depth, note = "full", FULL[pid]
        elif pid in ABSTRACT:
            depth, note = "abstract", ABSTRACT[pid]
        else:
            depth, note = "metadata", ""
        rows.append((pid, p["published"][:7], p["title"].replace("|", "/"), ",".join(p.get("groups", [])[:3]), depth, note))
    order = {"full": 0, "abstract": 1, "metadata": 2}
    rows.sort(key=lambda r: (order[r[4]], r[1], r[0]))
    counts = {}
    for r in rows:
        counts[r[4]] = counts.get(r[4], 0) + 1
    lines = [
        "# Papers read: transformer research sweep",
        "",
        f"{len(rows)} unique arXiv records from 28 topic queries (2025-12 to 2026-12 prioritized plus "
        f"foundational). Depth: {counts.get('full', 0)} full-text, {counts.get('abstract', 0)} abstract, "
        f"{counts.get('metadata', 0)} metadata/title scans.",
        "",
        "Depth key: `full` = method and results read from paper text; `abstract` = title and abstract; "
        "`metadata` = title, date, category triaged. Dates are submission months.",
        "",
        "| # | arXiv | Date | Title | Themes | Depth | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, (pid, date, title, themes, depth, note) in enumerate(rows, 1):
        lines.append(f"| {i} | {pid} | {date} | {title[:110]} | {themes} | {depth} | {note[:70]} |")
    lines.append("")
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {OUT}: {len(rows)} rows {counts}")


if __name__ == "__main__":
    main()
