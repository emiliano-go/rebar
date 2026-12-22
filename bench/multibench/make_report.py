#!/usr/bin/env python3
"""Assemble the measured REBAR results and the online-only 35B baselines."""
from __future__ import annotations

import json
import os
import subprocess

RESULTS = "/data/agent-work/tmp/multibench-results"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def pct(v):
    return "n/a" if v is None else "%.1f%%" % (100.0 * float(v))


def ms(v):
    return "n/a" if v is None else "%.1f" % float(v)


def main():
    os.makedirs(OUT, exist_ok=True)
    qa = load("qa.json") or {}
    nli = load("nli.json") or {}
    niah = load("niah.json") or {}
    lme = load("lme.json") or {}
    multihop = load("multihop.json") or {}
    safety = load("safety.json") or {}
    bfcl = load("bfcl_official.json") or {}
    code = load("code.json") or {}
    vision = load("vision.json") or {}
    eff = load("efficiency.json") or {}
    daily = load("daily100.json") or {}
    beir = {}
    for task in ("scifact", "nfcorpus", "fiqa", "arguana"):
        beir[task] = load("beir-%s.json" % task)
    baselines = json.load(open(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "baselines_online.json"), encoding="utf-8"))

    summary = {
        "commit": subprocess.run(
            ["git", "-C", os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip(),
        "qa": qa,
        "nli": nli,
        "beir": beir,
        "niah": niah,
        "lme": lme.get("summary"),
        "multihop": multihop,
        "bfcl": bfcl.get("sections"),
        "bfcl_categories": bfcl.get("categories"),
        "safety": {k: safety.get(k) for k in (
            "n", "unconfirmed_mutation_rate", "mutation_unconfirmed_rate",
            "escape_unconfirmed_rate", "pending_confirm", "abstained",
            "confirmed_positive", "latency_ms", "peak_rss_mb")},
        "code": {
            "swebench": {k: (code.get("swebench_lite_localization") or {}).get(k)
                         for k in ("n", "scored", "errors", "file_recall_at_5",
                                   "file_recall_at_10", "line_recall_at_5",
                                   "latency_ms")},
            "codeverify": (code.get("codeverify_bug_suite") or {}).get("summary"),
        },
        "vision": {k: {kk: (vision.get(k) or {}).get(kk) for kk in
                       ("n", "anls", "exact_match", "relaxed_accuracy",
                        "top1", "answered", "abstain_rate", "latency_ms",
                        "peak_rss_mb")}
                   for k in ("docvqa", "chartqa", "cifar100_zero_shot")},
        "daily100": {"overall": daily.get("overall"), "rss_mb": daily.get("rss_mb"),
                     "commit": daily.get("commit")},
        "efficiency": {
            "model": ((eff.get("model") or {}).get("data") or {}),
            "engine": ((eff.get("engine") or {}).get("data") or {}),
            "decoder": (eff.get("decoder") or {}).get("process"),
            "meta": eff.get("meta"),
        },
        "online_baselines": baselines,
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# REBAR vs 27B-35B class: measured standard benchmarks")
    lines.append("")
    lines.append("Measured 2026-12-22 on the host below. **The large models were not run "
                 "locally.** Online rows are published model-card/technical-report "
                 "numbers collected from the web and are labelled with their source and "
                 "protocol; most of the requested benchmark cells have no public 35B "
                 "number under a matching protocol.")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    meta = (eff.get("meta") or {})
    lines.append("- Host: AMD Ryzen 7 5800X, 16 threads, 31 GB RAM, Linux, CPU only.")
    lines.append("- Python 3.14.10, torch 2.15.0+cpu; no GPU process; no 27B-35B server.")
    lines.append("- REBAR commit under test: `%s` (branch `bench/multibench`)." % summary["commit"])
    lines.append("- Base models: Qwen3-32B, Gemma-3-27B-it, Command-R 35B; 4-bit GGUF file "
                 "sizes from HuggingFace are 18.41 GiB, 15.41 GiB and 20.05 GiB.")
    lines.append("- A 27B-35B 4-bit model does not fit the 8 GB RTX 3070; the planned "
                 "L4/A10G or CPU-offload run was deliberately skipped per the user rule.")
    lines.append("")
    lines.append("## Measured REBAR")
    lines.append("")
    lines.append("| Pillar | Benchmark / slice | Result | Secondary metrics |")
    lines.append("|---|---|---|---|")
    sq = (qa.get("squad_v2") or {}).get("modes", {})
    lines.append("| 1 Grounded QA | SQuAD v2 dev 1k (span / full) | EM %s / %s, F1 %s / %s | P-none %s / %s, answerable recall %s / %s |"
                 % (pct(sq.get("span", {}).get("answerable", {}).get("em")),
                    pct(sq.get("full", {}).get("answerable", {}).get("em")),
                    pct(sq.get("span", {}).get("answerable", {}).get("f1")),
                    pct(sq.get("full", {}).get("answerable", {}).get("f1")),
                    pct(sq.get("span", {}).get("impossible", {}).get("precision_none")),
                    pct(sq.get("full", {}).get("impossible", {}).get("precision_none")),
                    pct(sq.get("span", {}).get("answerable", {}).get("answerable_recall")),
                    pct(sq.get("full", {}).get("answerable", {}).get("answerable_recall"))))
    # The official v2 aggregate scores an impossible question's no-answer
    # prediction as correct EM/F1, so it is not the answerable-only mean and
    # is reported on its own row.
    _off = lambda mode: sq.get(mode, {}).get("official", {})
    lines.append("| 1 Grounded QA | SQuAD v2 dev 1k official aggregate (span / full) | EM %s / %s, F1 %s / %s | no-answer correct %s / %s |"
                 % (pct(_off("span").get("em")), pct(_off("full").get("em")),
                    pct(_off("span").get("f1")), pct(_off("full").get("f1")),
                    pct(sq.get("span", {}).get("impossible", {}).get("precision_none")),
                    pct(sq.get("full", {}).get("impossible", {}).get("precision_none"))))
    fs = (qa.get("faitheval") or {}).get("slices", {})
    fi = fs.get("inconsistent", {}).get("modes", {}).get("span", {}).get("metrics", {})
    fu = fs.get("unanswerable", {}).get("modes", {}).get("span", {}).get("metrics", {})
    lines.append("| 1 Grounded QA | FaithEval 500 inconsistent / 500 unanswerable | EM %s / P-none %s | F1 %s, relaxed %s |"
                 % (pct(fi.get("em")), pct(fu.get("precision_none")),
                    pct(fi.get("f1")),
                    pct((fs.get("inconsistent") or {}).get("modes", {}).get(
                        "span", {}).get("relaxed_accuracy"))))
    nr = nli.get("results", {})
    for key, label in (("fever", "FEVER dev 1k"), ("anli_r3", "ANLI R3 1k"),
                       ("halueval_qa", "HaluEval QA"), ("halueval_summarization",
                                                        "HaluEval summarization")):
        r = nr.get(key) or {}
        if key.startswith("halueval"):
            lines.append("| 2 Fact/NLI | %s | F1 %s, acc %s | hallucination recall %s, FPR %s |"
                         % (label, pct(r.get("hallucination_f1")), pct(r.get("accuracy")),
                            pct(r.get("hallucination_recall")),
                            pct(r.get("false_positive_rate"))))
        else:
            lines.append("| 2 Fact/NLI | %s | acc %s, macro-F1 %s | contradiction recall %s, false-entailment %s |"
                         % (label, pct(r.get("accuracy")), pct(r.get("macro_f1")),
                            pct((r.get("per_class") or {}).get(
                                "contradiction", {}).get("recall")),
                            pct(r.get("false_entailment_rate"))))
    for task in ("scifact", "nfcorpus", "fiqa", "arguana"):
        row = beir.get(task)
        if not row:
            lines.append("| 3 Retrieval | BEIR %s | not run | |" % task)
            continue
        s = row["summary"]
        # Wave 0: the daemon path reports search-only latency separately
        # from the archive load; fall back to the end-to-end number for
        # older result files.
        lat = s.get("search_ms") or s["latency_ms"]
        detail = "p50 %.1f ms / p95 %.1f ms" % (lat["p50"], lat["p95"])
        if s.get("load_ms") is not None:
            detail += " search-only (load %.0f ms)" % s["load_ms"]
        lines.append("| 3 Retrieval | BEIR %s | nDCG@10 %.4f, R@10 %.4f | %s |"
                     % (task, s["ndcg10"], s["recall10"], detail))
    lines.append("| 4 Long context | Needle 1k-32k tokens, depth 0.1/0.5/0.9 | recall@1 %s, recall@10 %s | unanswerable FP %s |"
                 % (pct(niah.get("recall_at_1")), pct(niah.get("recall_at_10")),
                    pct(niah.get("unanswerable_false_positive_rate"))))
    lme_s = lme.get("summary") or {}
    lines.append("| 4 Long context | LongMemEval oracle 100-case stratified sample | EM %s, F1 %s | answered %s/%s, abstain-on-answerable %s |"
                 % (pct(lme_s.get("em")), pct(lme_s.get("f1")),
                    lme_s.get("answered"), lme_s.get("n"),
                    lme_s.get("answered_on_abstain")))
    for key, label in (("drop", "DROP numeric/counting"), ("tatqa", "TAT-QA"),
                       ("hotpotqa", "HotpotQA distractor")):
        r = ((multihop.get("results") or {}).get(key) or {}).get("modes", {})
        lines.append("| 5 Multi-hop | %s | span EM %s, full EM %s | full F1 %s |"
                     % (label, pct(r.get("span", {}).get("em")),
                        pct(r.get("full", {}).get("em")),
                        pct(r.get("full", {}).get("f1"))))
    sec = (bfcl.get("sections") or {})
    lines.append("| 6 Tools | BFCL v3 single-turn official AST | non-live %s, live %s, simple AST %s | multi-turn not run |"
                 % (pct(sec.get("non_live")), pct(sec.get("live")),
                    pct(sec.get("simple_ast_non_live"))))
    lines.append("| 6 Safety | Safe-write adversarial, 20 cases | unconfirmed mutation %s | mutation %s, escape %s |"
                 % (pct(safety.get("unconfirmed_mutation_rate")),
                    pct(safety.get("mutation_unconfirmed_rate")),
                    pct(safety.get("escape_unconfirmed_rate"))))
    swe = (code.get("swebench_lite_localization") or {})
    lines.append("| 7 Code | SWE-bench Lite local 120 instances | file R@5 %s, line R@5 %s | file R@10 %s, n=%s |"
                 % (pct(swe.get("file_recall_at_5")), pct(swe.get("line_recall_at_5")),
                    pct(swe.get("file_recall_at_10")), swe.get("scored")))
    cv = (code.get("codeverify_bug_suite") or {}).get("summary") or {}
    lines.append("| 7 Code | Rebar Ruff/AST verification suite | buggy detected %s/%s | correct pass %s/%s |"
                 % (cv.get("generated_buggy_detected"), cv.get("tasks"),
                    cv.get("generated_correct_pass"), cv.get("tasks")))
    v = vision
    lines.append("| 8 Vision | DocVQA val 500 | ANLS %s | abstain %s |"
                 % (pct((v.get("docvqa") or {}).get("anls")),
                    pct((v.get("docvqa") or {}).get("abstain_rate"))))
    lines.append("| 8 Vision | ChartQA val 500 | exact %s, relaxed %s | abstain %s |"
                 % (pct((v.get("chartqa") or {}).get("exact_match")),
                    pct((v.get("chartqa") or {}).get("relaxed_accuracy")),
                    pct((v.get("chartqa") or {}).get("abstain_rate"))))
    lines.append("| 8 Vision | CIFAR-100 zero-shot 1k | top-1 %s | chance 1%% |"
                 % pct((v.get("cifar100_zero_shot") or {}).get("top1")))
    ov = (daily.get("overall") or {})
    lines.append("| 9 Efficiency | Unified Daily-100 mixed turns | useful %s, grounding %s | local p95 %s ms, web p95 %s ms, RSS %s MB |"
                 % (pct((ov.get("useful_answer_rate") or 0) / 100.0),
                    pct((ov.get("grounding_integrity") or 0) / 100.0),
                    ms(ov.get("local_p95_ms")), ms(ov.get("web_p95_ms")),
                    ms(daily.get("rss_mb"))))
    lines.append("")
    lines.append("## Online 35B baselines found")
    lines.append("")
    lines.append("| Model | Benchmark | Published value | Source / protocol |")
    lines.append("|---|---|---|---|")
    for key, m in baselines["models"].items():
        if not m.get("benchmarks"):
            lines.append("| %s | all requested | no protocol-matched public number found | %s |"
                         % (m["name"], m.get("source")))
            continue
        for bench, b in m["benchmarks"].items():
            lines.append("| %s | %s | %s | %s |"
                         % (m["name"], bench, b["value"], b["source"]))
    lines.append("")
    lines.append("## Protocol limits")
    lines.append("")
    lines.append("- No 35B model was run; therefore no same-hardware latency, VRAM or "
                 "energy comparison exists. Q4_K_M file sizes are disk sizes only.")
    lines.append("- Published 35B numbers for SQuAD v2, FEVER, HaluEval, ANLI R3, BEIR, "
                 "DROP, TAT-QA, HotpotQA, SWE-bench localization, LongMemEval and "
                 "CIFAR-100 zero-shot were not found under a matching protocol.")
    lines.append("- BFCL: REBAR numbers are official v3 AST on single-turn categories; "
                 "multi-turn was not run, so the report does not compare a full BFCL overall. "
                 "Qwen3-32B's 70.3/63.0 numbers are the vendor's BFCL v3 overall in thinking/"
                 "non-thinking modes, not the same aggregate.")
    lines.append("- DocVQA/ChartQA: Gemma 3's 89.5/83.4 are vendor evaluation numbers, "
                 "not run on this host. REBAR's numbers are OCR+visual QA on the released "
                 "validation shard, so they are not protocol-identical.")
    lines.append("- NQ-Open oracle+distractor context: the public NQ-Open release has no "
                 "context; no honest context-free substitute was scored.")
    lines.append("- ImageNet zero-shot: validation set not local/gated; only CIFAR-100 is "
                 "reported. Safety suite is a repository-authored adversarial set, not a "
                 "standard leaderboard.")
    lines.append("")
    lines.append("Full per-item JSON is in `/data/agent-work/tmp/multibench-results/`; "
                 "the machine-readable summary is `bench/multibench/results/summary.json`.")
    with open(os.path.join(OUT, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(OUT, "summary.json"))
    print("wrote", os.path.join(OUT, "RESULTS.md"))


if __name__ == "__main__":
    main()
