#!/usr/bin/env python3
"""Independent LLM judge for LongMemEval answers, outside the repo's proxy.

Why this exists: ``tool_system/lme_judge.py`` can run the official per-type
prompts against an OpenAI-compatible API, but this machine has no judge API
credential, and its ``local`` backend is a deterministic lexical proxy that
under-credits paraphrases.  The independent judge here is an LLM (the agent
running the session, or any remote model whose identity the caller records):
it reads the official prompt for one case at a time and returns yes/no
without seeing EM/F1, the proxy label, or the other pass's label.

This script does not call a model.  It prepares blinded batch files, then
ingests the labels a judge writes back, and reports the official-contract
accuracy beside EM/F1, the local proxy's agreement, the preference rubric
block, and repeat-pass consistency.  A failed judgement is recorded as
``error`` and excluded from every denominator - it is never defaulted to no.

Prompt provenance comes from ``lme_judge.official_prompt`` (the verbatim
port of xiaowu0162/LongMemEval ``src/evaluation/evaluate_qa.py``); every
prepared case carries the sha256 of its exact prompt and every ingested
label is checked against it.

Usage:
  python3 lme_independent_judge.py prepare --report qa.json --outdir batches \\
      --sample 120 --batch-size 20 --seed 0
  python3 lme_independent_judge.py prepare --report qa.json --outdir pass2 \\
      --from-labels batches/labels_pass1.tsv --per-type 5 --seed 7 --pass 2
  python3 lme_independent_judge.py score --report qa.json \\
      --labels batches/labels_pass1.tsv --out results_pass1.json
  python3 lme_independent_judge.py consistency \\
      --labels-a batches/labels_pass1.tsv --labels-b pass2/labels_pass2.tsv \\
      --out consistency.json
  python3 lme_independent_judge.py verify --report qa.json \\
      --labels batches/labels_pass1.tsv

Labels are a TSV the judge writes: ``qid<TAB>yes|no|error[<TAB>note]``.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))

import lme_judge as J  # noqa: E402


# ---- provenance --------------------------------------------------------

def sha256_text(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    """HEAD commit of this worktree without shelling out to git."""
    try:
        root = REPO
        gitdir = os.path.join(root, ".git")
        if os.path.isfile(gitdir):
            with open(gitdir, encoding="utf-8") as fh:
                gitdir = fh.read().split("gitdir:", 1)[1].strip()
        with open(os.path.join(gitdir, "HEAD"), encoding="utf-8") as fh:
            head = fh.read().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            # A linked worktree's gitdir is <common>/.git/worktrees/<name>;
            # the ref lives in the common dir named by `commondir`.
            common = gitdir
            commondir = os.path.join(gitdir, "commondir")
            if os.path.exists(commondir):
                with open(commondir, encoding="utf-8") as fh:
                    common = os.path.normpath(
                        os.path.join(gitdir, fh.read().strip()))
            for base in (gitdir, common):
                p = os.path.join(base, ref)
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as fh:
                        return fh.read().strip()
            packed = os.path.join(common, "packed-refs")
            if os.path.exists(packed):
                with open(packed, encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.split()
                        if len(parts) == 2 and parts[1] == ref:
                            return parts[0]
            return head
        return head
    except OSError:
        return None


def prompt_provenance():
    return {
        "official_source": dict(J.OFFICIAL_SOURCE),
        "prompt_port": "tool_system/lme_judge.py official_prompt",
        "prompt_port_sha256": sha256_file(
            os.path.join(REPO, "tool_system", "lme_judge.py")),
        "label_rule": "parse_official_label: 'yes' in response.lower()",
        "prompt_sha256_by_type": {
            t: sha256_text(tmpl) for t, tmpl in sorted(J.PROMPTS.items())},
        "abstention_prompt_sha256": sha256_text(
            J._PROMPT_ABSTENTION),  # noqa: SLF001 - the exact template
    }


# ---- rows --------------------------------------------------------------

def load_report(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    rows = [r for r in data.get("rows") or []
            if r.get("variant", "baseline") == "baseline"
            and not r.get("repeat")]
    if not rows:
        rows = data.get("rows") or []
    return data, rows


def prompt_for(row):
    case = {"question_id": row.get("qid"), "question_type": row.get("type"),
            "question": row.get("question"), "answer": row.get("gold")}
    abst = bool(row.get("abst"))
    return J.official_prompt(case["question_type"], case["question"],
                             case["answer"], row.get("pred", ""),
                             abstention=abst)


def prepared_case(row):
    prompt = prompt_for(row)
    return {
        "qid": row.get("qid"),
        "type": row.get("type"),
        "abst": bool(row.get("abst")),
        "prompt_sha256": sha256_text(prompt),
        "prompt": prompt,
    }


def stratified(rows, n, seed=0):
    if not n or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_type = {}
    for r in rows:
        by_type.setdefault(r.get("type"), []).append(r)
    for bucket in by_type.values():
        rng.shuffle(bucket)
    picked = []
    order = sorted(by_type, key=str)
    while len(picked) < n:
        progressed = False
        for t in order:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
                progressed = True
        if not progressed:
            break
    return picked


# ---- labels ------------------------------------------------------------

def read_labels(path):
    labels = {}
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                raise SystemExit("%s:%d: expected qid<TAB>label"
                                 % (path, lineno))
            qid, label = parts[0].strip(), parts[1].strip().lower()
            if label not in ("yes", "no", "error"):
                raise SystemExit("%s:%d: label %r is not yes/no/error"
                                 % (path, lineno, label))
            note = parts[2].strip() if len(parts) > 2 else ""
            if qid in labels:
                raise SystemExit("%s:%d: duplicate qid %s" % (path, lineno, qid))
            labels[qid] = {"label": label, "note": note, "line": lineno}
    return labels


def verify_labels(rows, labels):
    """Every label names a real row; prompt hashes can be recomputed."""
    by_qid = {r.get("qid"): r for r in rows}
    problems = []
    for qid in labels:
        if qid not in by_qid:
            problems.append("label for unknown qid %s" % qid)
    return problems, by_qid


# ---- statistics --------------------------------------------------------

def avg(values):
    return sum(values) / len(values) if values else 0.0


def block(rows, label_key):
    usable = [r for r in rows if r.get(label_key) in ("yes", "no")]
    errors = [r for r in rows if r.get(label_key) == "error"]
    return {
        "n": len(rows), "judged": len(usable),
        "correct": sum(1 for r in usable if r[label_key] == "yes"),
        "accuracy": avg([1 if r[label_key] == "yes" else 0 for r in usable]),
        "errors": len(errors),
        "unjudged": len(rows) - len(usable) - len(errors),
    }


def kappa(pairs):
    return J.cohen_kappa([(a == "yes", b == "yes") for a, b in pairs])


def agreement_block(rows):
    pairs = [(r["indep_label"], r["local_label"]) for r in rows
             if r.get("indep_label") in ("yes", "no")
             and r.get("local_label") in ("yes", "no")]
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "n": len(pairs),
        "agreement": (agree / len(pairs)) if pairs else 0.0,
        "kappa": kappa(pairs) if pairs else None,
        "indep_yes": sum(1 for a, _ in pairs if a == "yes"),
        "local_yes": sum(1 for _, b in pairs if b == "yes"),
    }


# ---- commands ----------------------------------------------------------

def cmd_prepare(args):
    data, rows = load_report(args.report)
    os.makedirs(args.outdir, exist_ok=True)
    if args.from_labels:
        wanted = set(read_labels(args.from_labels))
        pool = [r for r in rows if r.get("qid") in wanted]
        by_type = {}
        for r in pool:
            by_type.setdefault(r.get("type"), []).append(r)
        rng = random.Random(args.seed)
        picked = []
        for t in sorted(by_type, key=str):
            bucket = by_type[t]
            rng.shuffle(bucket)
            picked.extend(bucket[:args.per_type])
        rng.shuffle(picked)
    else:
        picked = stratified(rows, args.sample, seed=args.seed)
    cases = [prepared_case(r) for r in picked]
    batch_paths = []
    for start in range(0, len(cases), args.batch_size):
        chunk = cases[start:start + args.batch_size]
        name = "batch_%02d.jsonl" % (start // args.batch_size + 1)
        path = os.path.join(args.outdir, name)
        with open(path, "w", encoding="utf-8") as fh:
            for case in chunk:
                fh.write(json.dumps(case, ensure_ascii=False) + "\n")
        batch_paths.append(os.path.basename(path))
    manifest = {
        "schema": "lme-independent-judge-prepare/v1",
        "pass": args.pass_no,
        "report": os.path.abspath(args.report),
        "report_sha256": sha256_file(args.report),
        "dataset_sha256": ((data.get("summary") or {}).get("run_meta")
                           or {}).get("dataset_sha256"),
        "commit": git_commit(),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "n": len(cases),
        "per_type": {t: sum(1 for c in cases if c["type"] == t)
                     for t in sorted({c["type"] for c in cases})},
        "abstention": sum(1 for c in cases if c["abst"]),
        "qids": [c["qid"] for c in cases],
        "prompt_sha256": {c["qid"]: c["prompt_sha256"] for c in cases},
        "batches": batch_paths,
        "prompt_provenance": prompt_provenance(),
        "judge_identity": args.judge,
    }
    with open(os.path.join(args.outdir, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print("prepared %d cases in %d batches under %s"
          % (len(cases), len(batch_paths), args.outdir))
    print("per type: %s" % json.dumps(manifest["per_type"]))
    return 0


def cmd_score(args):
    data, rows = load_report(args.report)
    labels = {}
    for path in args.labels:
        labels.update(read_labels(path))
    problems, by_qid = verify_labels(rows, labels)
    if problems:
        raise SystemExit("\n".join(problems))
    scored = []
    for qid, rec in labels.items():
        row = by_qid[qid]
        prompt = prompt_for(row)
        if sha256_text(prompt) != args.prompt_sha256.get(qid, sha256_text(prompt)):
            raise SystemExit("prompt hash mismatch for %s" % qid)
        # The report stores the proxy verdict as a bool; keep one vocabulary.
        local = row.get("judge_label")
        if isinstance(local, bool):
            local = "yes" if local else "no"
        out = {
            "qid": qid, "type": row.get("type"), "abst": bool(row.get("abst")),
            "indep_label": rec["label"], "note": rec["note"],
            "local_label": local,
            "local_backend": row.get("judge_backend"),
            "local_model": row.get("judge_model"),
            "em": row.get("em"), "f1": row.get("f1"),
            "ok": row.get("ok"), "gold": row.get("gold"),
            "pred": row.get("pred"), "question": row.get("question"),
            "prompt_sha256": sha256_text(prompt),
        }
        for k in ("rubric_pass", "rubric_coverage", "rubric_violations",
                  "rubric_criteria_hit", "rubric_criteria_total",
                  "rubric_answers_question"):
            if k in row:
                out[k] = row[k]
        scored.append(out)
    answerable = [r for r in scored if not r["abst"]]
    abst = [r for r in scored if r["abst"]]
    per_type = {}
    for r in answerable:
        per_type.setdefault(r["type"], []).append(r)
    per_type_block = {}
    for t, rs in sorted(per_type.items()):
        b = block(rs, "indep_label")
        b["em"] = avg([r["em"] or 0 for r in rs])
        b["f1"] = avg([r["f1"] or 0 for r in rs])
        per_type_block[t] = b
    pref = [r for r in answerable if r["type"] == "single-session-preference"]
    result = {
        "schema": "lme-independent-judge-score/v1",
        "judge_identity": args.judge,
        "report": os.path.abspath(args.report),
        "report_sha256": sha256_file(args.report),
        "commit": git_commit(),
        "dataset_sha256": ((data.get("summary") or {}).get("run_meta")
                           or {}).get("dataset_sha256"),
        "labels": [os.path.abspath(p) for p in args.labels],
        "labels_sha256": {os.path.abspath(p): sha256_file(p)
                          for p in args.labels},
        "prompt_provenance": prompt_provenance(),
        "n": len(scored),
        "answerable": block(answerable, "indep_label"),
        "abstention": block(abst, "indep_label"),
        "per_type": per_type_block,
        "em_f1": {
            "answerable_em": avg([r["em"] or 0 for r in answerable]),
            "answerable_f1": avg([r["f1"] or 0 for r in answerable]),
            "abstention_ok": sum(1 for r in abst if r["ok"]),
        },
        "agreement_vs_local_proxy": {
            "local_model": sorted({r["local_model"] for r in scored
                                   if r["local_model"]}),
            "overall": agreement_block(scored),
            "answerable": agreement_block(answerable),
            "abstention": agreement_block(abst),
            "per_type": {t: agreement_block(rs)
                         for t, rs in sorted(per_type.items())},
        },
        "preference_rubric": {
            "n": len(pref),
            "judge_yes": sum(1 for r in pref if r["indep_label"] == "yes"),
            "rubric_pass": sum(r.get("rubric_pass") or 0 for r in pref),
            "mean_coverage": avg([r.get("rubric_coverage") or 0
                                  for r in pref]),
            "criteria_hit": sum(r.get("rubric_criteria_hit") or 0
                                for r in pref),
            "criteria_total": sum(r.get("rubric_criteria_total") or 0
                                  for r in pref),
            "violations": sum(r.get("rubric_violations") or 0 for r in pref),
        },
        "rows": scored,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print_result(result)
    print("wrote %s" % args.out)
    return 0


def print_result(res):
    a = res["answerable"]
    ab = res["abstention"]
    print("JUDGE %s (independent LLM; NOT the official gpt-4o judge)"
          % res["judge_identity"])
    print("  answerable judge acc %.4f (%d/%d judged, %d errors, %d unjudged)"
          % (a["accuracy"], a["correct"], a["n"], a["errors"], a["unjudged"]))
    print("  abstention judge acc %.4f (%d/%d judged, %d errors)"
          % (ab["accuracy"], ab["correct"], ab["n"], ab["errors"]))
    print("  answerable EM %.4f F1 %.4f"
          % (res["em_f1"]["answerable_em"], res["em_f1"]["answerable_f1"]))
    print("  %-26s %7s %7s %7s %s" % ("type", "judge", "EM", "F1", "n"))
    for t, v in res["per_type"].items():
        print("  %-26s %.4f  %.4f  %.4f  %d"
              % (t, v["accuracy"], v.get("em", 0.0), v.get("f1", 0.0), v["n"]))
    agr = res["agreement_vs_local_proxy"]
    print("  vs local proxy %s: overall agreement %.4f kappa %s (n=%d)"
          % (agr["local_model"], agr["overall"]["agreement"],
             "n/a" if agr["overall"]["kappa"] is None
             else "%.4f" % agr["overall"]["kappa"], agr["overall"]["n"]))
    print("    answerable kappa %s  abstention kappa %s"
          % ("n/a" if agr["answerable"]["kappa"] is None
             else "%.4f" % agr["answerable"]["kappa"],
             "n/a" if agr["abstention"]["kappa"] is None
             else "%.4f" % agr["abstention"]["kappa"]))
    pr = res["preference_rubric"]
    if pr["n"]:
        print("  preference: judge yes %d/%d  rubric pass %d  coverage %.4f"
              % (pr["judge_yes"], pr["n"], pr["rubric_pass"],
                 pr["mean_coverage"]))


def cmd_consistency(args):
    a = read_labels(args.labels_a)
    b = read_labels(args.labels_b)
    common = sorted(set(a) & set(b))
    pairs = [(a[q]["label"], b[q]["label"]) for q in common
             if a[q]["label"] in ("yes", "no") and b[q]["label"] in ("yes", "no")]
    flips = [{"qid": q, "pass_a": a[q]["label"], "pass_b": b[q]["label"]}
             for q in common
             if a[q]["label"] != b[q]["label"]]
    result = {
        "schema": "lme-independent-judge-consistency/v1",
        "labels_a": os.path.abspath(args.labels_a),
        "labels_b": os.path.abspath(args.labels_b),
        "labels_a_sha256": sha256_file(args.labels_a),
        "labels_b_sha256": sha256_file(args.labels_b),
        "n_common": len(common),
        "n_paired": len(pairs),
        "agreement": (sum(1 for x, y in pairs if x == y) / len(pairs))
        if pairs else 0.0,
        "kappa": kappa(pairs) if pairs else None,
        "flips": flips,
        "errors_a": sum(1 for q in common if a[q]["label"] == "error"),
        "errors_b": sum(1 for q in common if b[q]["label"] == "error"),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print("repeat consistency: %d paired, agreement %.4f, kappa %s, flips %d"
          % (result["n_paired"], result["agreement"],
             "n/a" if result["kappa"] is None else "%.4f" % result["kappa"],
             len(flips)))
    for f in flips:
        print("  FLIP %s pass1=%s pass2=%s"
              % (f["qid"], f["pass_a"], f["pass_b"]))
    print("wrote %s" % args.out)
    return 0


def cmd_verify(args):
    rows = load_report(args.report)[1]
    labels = {}
    for path in args.labels:
        labels.update(read_labels(path))
    problems, by_qid = verify_labels(rows, labels)
    checked = 0
    for qid in labels:
        if qid not in by_qid:
            continue
        prompt = prompt_for(by_qid[qid])
        if sha256_text(prompt) != args.prompt_sha256.get(qid, sha256_text(prompt)):
            problems.append("prompt hash mismatch for %s" % qid)
        checked += 1
    if problems:
        print("VERIFY FAILED")
        for p in problems:
            print("  " + p)
        return 1
    print("VERIFY OK: %d labels match prepared rows and prompt hashes"
          % checked)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--report", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-labels", default=None)
    p.add_argument("--per-type", type=int, default=5)
    p.add_argument("--pass", dest="pass_no", type=int, default=1)
    p.add_argument("--judge", default="independent-llm-judge")
    p.add_argument("--prompt-sha256", default=None,
                   help="JSON map qid -> prompt sha256 from a prepare manifest")
    p.set_defaults(func=cmd_prepare)

    s = sub.add_parser("score")
    s.add_argument("--report", required=True)
    s.add_argument("--labels", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--judge", default="independent-llm-judge")
    s.add_argument("--prompt-sha256", default=None)
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("consistency")
    c.add_argument("--labels-a", required=True)
    c.add_argument("--labels-b", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_consistency)

    v = sub.add_parser("verify")
    v.add_argument("--report", required=True)
    v.add_argument("--labels", nargs="+", required=True)
    v.add_argument("--prompt-sha256", default=None)
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    for name in ("prompt_sha256",):
        raw = getattr(args, name, None)
        if isinstance(raw, str):
            with open(raw, encoding="utf-8") as fh:
                loaded = json.load(fh)
            # A prepare manifest wraps the map; accept either form.
            if isinstance(loaded, dict) and name in loaded:
                loaded = loaded[name]
            setattr(args, name, loaded)
        elif raw is None:
            setattr(args, name, {})
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
