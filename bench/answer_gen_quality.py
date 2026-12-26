#!/usr/bin/env python3
"""LM-half quality rubric for the verbose answer generator.

Metrics (prose = generated answer with the Sources/Confidence/Caveat/Next
step packet block removed):
- quote_verbatim_rate: share of quoted spans (`"..."` / `“...”`) of at least
  8 chars whose normalized text appears verbatim in the cited evidence
  (`[S<n>]` rows present in the prose).  Row-level quote_grounded_rate is the
  share of rows with at least one quote and every quote verbatim.
- nli_entailment: mean NLI entailment probability of each prose sentence
  (claim, citation markers stripped, >=3 content words) against the cited
  evidence, using a small open NLI cross-encoder
  (default MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli; loaded locally if cached,
  else downloaded).  Claims are `[S<n>]`-cited; uncited prose fails.
- unsupported_claim_rate: share of claims with entailment < 0.5
  (--nli-threshold).  unsupported_row_rate: rows with >=1 unsupported claim.
- citation_rate / grounding: has a citation; word overlap of prose with
  answer + cited evidence.
- latency_ms (wall clock of the whole pipeline call), gen_ms (generator
  call), abstain/fallback rates.

Slices: BFCL rows 0-19 guard, 20-39 dev, 40-99 holdout (--start/--end).
Probe JSONL (--probes): open SQuAD v2 validation only, NEVER BFCL; the
probe search/fetch functions return the probe's own open paragraph as a
single page, isolating the LM half with perfect retrieval.

Documented rubric thresholds (LM-half pass bar):
- projection agreement >= 90%
- citation_rate >= 90% of rows (100% of answered rows)
- quote_verbatim_rate >= 75%
- nli_entailment >= 0.70
- unsupported_claim_rate <= 20%
- no-evidence probes must abstain (empty value, no generated prose);
  fallback rate on evidence rows <= 20%
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system"), os.path.join(ROOT, "bench")]

os.environ.setdefault("REBAR_WEB_CACHE_DIR", "bench/web_cache_norm_full")
os.environ["REBAR_WEB_ROI"] = "0"
os.environ["REBAR_WEB_BHC_TEXT"] = "0"
os.environ["REBAR_WEB_ANSWER_GENERATOR"] = "1"

_QUOTE_RE = re.compile(r'"([^"\n]{8,})"|\u201c([^\u201d\n]{8,})\u201d')
_CITE_RE = re.compile(r"\[S(\d+)\]")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_LEAD_RE = re.compile(
    r"(?i)^(?:the (?:source|evidence) (?:states|reports|says|confirms|shows)"
    r"(?: that| this)?|according to the source|based on the evidence|"
    r"this means(?: that)?|therefore|thus|so)\s*[:,]?\s*")
_META_ONLY = {
    "this is supported by the source", "the quoted evidence directly supports it",
}


def norm_span(text: str) -> str:
    return " ".join(
        "".join(ch if ch.isalnum() else " " for ch in str(text or "").lower()).split())


def split_prose(value: str) -> str:
    v = str(value or "")
    for marker in ("\n\nSources:", "\nSources:"):
        if marker in v:
            v = v.split(marker, 1)[0]
    return v.strip()


def prose_claims(value: str):
    prose = split_prose(value)
    out = []
    for sent in _SENT_RE.split(prose):
        s = _CITE_RE.sub(" ", sent)
        s = re.sub(r"\s+", " ", s).strip(" -")
        while True:
            s2 = _LEAD_RE.sub("", s, count=1).strip(" -:,")
            if s2 == s:
                break
            s = s2
        if s.lower().strip(" .") in _META_ONLY:
            continue
        if s and s[0].islower():
            s = s[0].upper() + s[1:]
        if len(re.findall(r"[A-Za-z0-9]+", s)) >= 3:
            out.append(s)
    return out


def cited_evidence(evidence, value: str):
    prose = split_prose(value)
    ids = {int(x) for x in _CITE_RE.findall(prose)}
    rows = []
    for i, item in enumerate(evidence or []):
        if isinstance(item, dict):
            cite = item.get("citation")
            try:
                cite_id = int(re.sub(r"\D", "", str(cite))) if cite else i + 1
            except ValueError:
                cite_id = i + 1
            text = str(item.get("text") or "")
            title = str(item.get("title") or "")
        else:
            cite_id, text, title = i + 1, str(item), ""
        if cite_id in ids:
            rows.append((cite_id, title, text))
    return ids, rows


def quote_checks(value: str, ev_rows):
    ev_norm = " ".join(
        norm_span(" ".join(str(x or "") for x in row)) for row in ev_rows)
    quotes = [a or b for a, b in _QUOTE_RE.findall(str(value or ""))]
    ok = []
    for q in quotes:
        qn = norm_span(q)
        ok.append(bool(qn) and qn in ev_norm)
    return quotes, ok


def load_nli(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    ent_idx = next((k for k, v in labels.items() if "entail" in v), 1)
    return tok, model, device, ent_idx


def nli_scores(pairs, model_name: str, batch_size: int = 16):
    import torch
    if not pairs:
        return []
    tok, model, device, ent_idx = load_nli(model_name)
    out = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = tok([p for p, h in batch], [h for p, h in batch],
                      padding=True, truncation=True, max_length=384,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, ent_idx]
            out.extend(float(x) for x in probs.cpu())
    return out


def summarize(rows, threshold: float):
    n = max(1, len(rows))

    def mean(key):
        vals = [float(r[key]) for r in rows]
        return sum(vals) / n if rows else 0.0

    lat = sorted(r["latency_ms"] for r in rows)
    p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0
    q_total = sum(r["n_quotes"] for r in rows)
    q_ok = sum(r["n_quotes_verbatim"] for r in rows)
    c_total = sum(r["n_claims"] for r in rows)
    return {
        "n": len(rows),
        "citation_rate": 100.0 * mean("has_citation"),
        "cited_evidence_found_rate": 100.0 * mean("cited_evidence_found"),
        "quote_verbatim_rate": 100.0 * q_ok / q_total if q_total else 0.0,
        "quote_grounded_row_rate": 100.0 * mean("quotes_grounded"),
        "nli_entailment": mean("nli_mean"),
        "unsupported_claim_rate": 100.0 * mean("unsupported_claim_share"),
        "unsupported_row_rate": 100.0 * mean("has_unsupported"),
        "n_claims": c_total,
        "grounding_word_overlap": 100.0 * mean("grounding"),
        "mean_words": mean("value_words"),
        "latency_ms_mean": mean("latency_ms"),
        "latency_ms_p50": statistics.median(lat) if lat else 0.0,
        "latency_ms_p95": p95,
        "gen_ms_mean": mean("gen_ms"),
        "abstain_rate": 100.0 * mean("abstain"),
        "fallback_rate": 100.0 * mean("fallback"),
        "empty_value_rate": 100.0 * mean("empty_value"),
        "nli_threshold": threshold,
    }


def run_rows(items, search_factory, fetch_factory, args):
    import bfcl_v4_official as V4
    from organ import web_ircot
    import organ.web_answer_generator as WAG
    from web_oracle_ablation import RecordingQA

    os.environ["REBAR_WEB_ANSWER_GENERATOR_CKPT"] = args.ckpt
    gen_times = []
    orig_generate = WAG.generate

    def timed_generate(*a, **kw):
        t0 = time.perf_counter()
        try:
            return orig_generate(*a, **kw)
        finally:
            gen_times.append((time.perf_counter() - t0) * 1000.0)

    WAG.generate = timed_generate
    qa = RecordingQA()
    out_rows = []
    nli_pairs = []  # (premise, hypothesis)
    claim_refs = []  # (row_index, claim_index, pair_index or None)
    try:
        for idx, item in enumerate(items):
            question = item["question"]
            search_fn = search_factory(item)
            fetch_fn = fetch_factory(item)
            before = len(gen_times)
            t0 = time.perf_counter()
            if item.get("probe_no_context"):
                res = web_ircot.run_web_reasoning_ircot(
                    question, search_fn=lambda q, t: [],
                    fetch_fn=lambda u, t: "", max_pages=1,
                    timeout_s=2.0, max_hops=1, qa=qa)
            else:
                res = web_ircot.run_web_reasoning_ircot(
                    question, search_fn=search_fn, fetch_fn=fetch_fn,
                    max_pages=4, timeout_s=8.0, max_hops=3, qa=qa)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            answer = str(res.get("answer") or "")
            value = str(res.get("value") or "")
            evidence = res.get("evidence") or []
            prose = split_prose(value)
            ids, ev_rows = cited_evidence(evidence, value)
            ev_text = " ".join(text for _, _, text in ev_rows)
            quotes, qok = quote_checks(value, ev_rows)
            claims = prose_claims(value)
            content = [w for w in re.findall(r"[a-z0-9]+", prose.lower())
                       if len(w) > 2]
            hay = (answer + " " + ev_text).lower()
            grounding = (sum(1 for w in content if w in hay)
                         / max(1, len(content))) if content else 0.0
            fallback = bool(value) and "**" in value and "Sources:" in value
            abstain = (not answer) or (not value)
            row = {
                "id": str(item.get("id", idx)),
                "slice": item.get("slice", ""),
                "question": question,
                "gold": item.get("gold", ""),
                "answerable": item.get("answerable"),
                "probe_no_context": bool(item.get("probe_no_context")),
                "answer": answer,
                "value": value,
                "prose": prose,
                "evidence": evidence,
                "prose_claims": claims,
                "quotes": quotes,
                "quote_verbatim": qok,
                "n_quotes": len(quotes),
                "n_quotes_verbatim": sum(bool(x) for x in qok),
                "quotes_grounded": 1.0 if (quotes and all(qok)) else 0.0,
                "cited_ids": sorted(ids),
                "cited_evidence_found": 1.0 if ev_rows else 0.0,
                "has_citation": 1.0 if _CITE_RE.search(prose) else 0.0,
                "n_claims": len(claims),
                "value_words": len(prose.split()),
                "grounding": grounding,
                "fallback": 1.0 if fallback else 0.0,
                "abstain": 1.0 if abstain else 0.0,
                "empty_value": 1.0 if not value else 0.0,
                "latency_ms": latency_ms,
                "gen_ms": sum(gen_times[before:]) if len(gen_times) > before else 0.0,
            }
            for claim_idx, claim in enumerate(claims):
                if ev_text and not fallback:
                    pair_idx = len(nli_pairs)
                    nli_pairs.append((ev_text, claim))
                else:
                    pair_idx = None
                claim_refs.append((len(out_rows), claim_idx, pair_idx))
            out_rows.append(row)
            print("%s slice=%s fallback=%s cit=%s ans=%r lat=%.0fms" % (
                row["id"], row["slice"], fallback, row["has_citation"],
                answer[:40], latency_ms), flush=True)
    finally:
        WAG.generate = orig_generate

    # Global NLI batch, mapped back to rows.
    scores = nli_scores(nli_pairs, args.nli_model)
    per_row = [[0.0] * r["n_claims"] for r in out_rows]
    for row_idx, claim_idx, pair_idx in claim_refs:
        if pair_idx is not None:
            per_row[row_idx][claim_idx] = scores[pair_idx]
    for row, row_scores in zip(out_rows, per_row):
        if row_scores:
            row["nli_scores"] = row_scores
            row["nli_mean"] = sum(row_scores) / len(row_scores)
            unsup = [s < args.nli_threshold for s in row_scores]
            row["unsupported_claim_share"] = sum(unsup) / len(unsup)
            row["has_unsupported"] = 1.0 if any(unsup) else 0.0
        else:
            row["nli_scores"] = []
            row["nli_mean"] = 0.0
            row["unsupported_claim_share"] = 1.0 if row["prose_claims"] else 0.0
            row["has_unsupported"] = 1.0 if row["prose_claims"] else 0.0
    return out_rows


def build_probes_from_squad(out_path: str, limit: int = 40):
    """Extract open SQuAD v2 validation probes (30 answerable, 10 no-answer).

    Uses system python3's pyarrow only to read the HuggingFace arrow cache.
    """
    import glob
    import subprocess
    pattern = os.path.expanduser(
        "~/.cache/huggingface/datasets/rajpurkar___squad_v2/squad_v2/"
        "0.0.0/*/squad_v2-validation.arrow")
    path = glob.glob(pattern)
    if not path:
        raise SystemExit("SQuAD v2 validation arrow cache not found")
    code = r'''
import json, pyarrow.ipc as ipc, sys
t = ipc.open_stream(sys.argv[1]).read_all()
ans, noans = [], []
for r in t.to_pylist():
    texts = (r.get("answers") or {}).get("text") or []
    item = {"id": "squad:" + str(r["id"]), "question": r["question"],
            "gold": texts[0] if texts else "",
            "answerable": bool(texts), "title": r["title"],
            "context": r["context"], "source": "squad_v2_validation"}
    if texts and len(ans) < 30:
        ans.append(item)
    elif not texts and len(noans) < 10:
        noans.append(item)
    if len(ans) >= 30 and len(noans) >= 10:
        break
print(json.dumps({"answerable": ans, "no_answer": noans}))
'''
    raw = subprocess.check_output(["python3", "-c", code, path[0]], text=True)
    data = json.loads(raw)
    rows = []
    for item in data["answerable"]:
        rows.append(item)
    for i, item in enumerate(data["no_answer"]):
        item = dict(item)
        item["probe_no_context"] = i >= 5
        if item["probe_no_context"]:
            item["context"] = ""
        rows.append(item)
    rows = rows[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("WROTE %s rows=%d" % (out_path, len(rows)))
    return rows


def structure_label(text: str) -> str:
    """Coarse structural class of a generated grounded answer."""
    prose = split_prose(text)
    first = _SENT_RE.split(prose)[0].strip() if prose else ""
    low = first.lower()
    if low.startswith("the answer is"):
        opener = "the-answer-is"
    elif low.startswith("based on the evidence"):
        opener = "based-on-evidence"
    elif low.startswith("according to the source"):
        opener = "according-to-source"
    elif low.startswith("the evidence shows"):
        opener = "evidence-shows"
    elif low.startswith("the source states"):
        opener = "source-states"
    elif low.startswith("the source confirms"):
        opener = "source-confirms"
    elif low.startswith("the evidence reports"):
        opener = "evidence-reports"
    elif low.startswith("the evidence says"):
        opener = "evidence-says"
    else:
        opener = "bare-answer"
    quote_pos = min([p for p in (first.find('"'), first.find("\u201c")) if p >= 0]
                    or [-1])
    order = "quote-first" if 0 <= quote_pos < 60 else "answer-first"
    return opener + "/" + order


def eval_val(args):
    """Direct generation on fresh held-out val rows (no pipeline)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from organ.web_answer_generator import project_short
    rows = [json.loads(l) for l in open(args.val_jsonl) if l.strip()]
    if args.val_count:
        rows = rows[:args.val_count]
    ckpt = torch.load(args.ckpt, map_location="cpu")
    base = ckpt.get("base_model", "google-t5/t5-small")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(base, local_files_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    max_in = int(ckpt.get("max_input", 512))
    max_tg = int(ckpt.get("max_target", 128))
    out_rows = []
    with torch.no_grad():
        for i, r in enumerate(rows):
            enc = tok([r["source"]], return_tensors="pt", truncation=True,
                      max_length=max_in)
            enc = {k: v.to(device) for k, v in enc.items()}
            gen = model.generate(**enc, max_new_tokens=max_tg,
                                 num_beams=1, do_sample=False)
            text = tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
            agree = norm_span(project_short(text)) == norm_span(r.get("answer", ""))
            content = [w for w in re.findall(r"[a-z0-9]+", text.lower())
                       if len(w) > 2]
            hay = (str(r.get("source") or "") + " " +
                   str(r.get("answer") or "")).lower()
            faith = (sum(1 for w in content if w in hay) / max(1, len(content)))
            quotes = [a or b for a, b in _QUOTE_RE.findall(text)]
            qok = [norm_span(q) in norm_span(str(r.get("source") or ""))
                   for q in quotes]
            out_rows.append({
                "id": str(r.get("chain_id", "")) + ":" + str(r.get("hop", i)),
                "answer": r.get("answer", ""), "target": r.get("target", ""),
                "generated": text, "structure": structure_label(text),
                "projection_agree": agree, "faithfulness": faith,
                "has_citation": bool(_CITE_RE.search(text)),
                "quotes": quotes, "quote_verbatim": qok,
                "n_quotes": len(quotes),
                "n_quotes_verbatim": sum(bool(x) for x in qok),
            })
    counts = {}
    for r in out_rows:
        counts[r["structure"]] = counts.get(r["structure"], 0) + 1
    n = max(1, len(out_rows))
    q_total = sum(r["n_quotes"] for r in out_rows)
    report = {
        "ckpt": args.ckpt, "val_jsonl": args.val_jsonl, "n": len(out_rows),
        "projection_agreement": 100.0 * sum(r["projection_agree"] for r in out_rows) / n,
        "citation_rate": 100.0 * sum(r["has_citation"] for r in out_rows) / n,
        "faithfulness": 100.0 * sum(r["faithfulness"] for r in out_rows) / n,
        "mean_words": sum(len(r["generated"].split()) for r in out_rows) / n,
        "quote_verbatim_rate": (100.0 * sum(r["n_quotes_verbatim"] for r in out_rows)
                                / q_total if q_total else 0.0),
        "n_distinct_structures": len(counts),
        "structure_counts": counts,
        "rows": out_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                     indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=40)
    ap.add_argument("--probes", default="")
    ap.add_argument("--build-probes", default="")
    ap.add_argument("--val-jsonl", default="")
    ap.add_argument("--val-count", type=int, default=50)
    ap.add_argument("--ckpt",
                    default="models/web_answer_generator/t5_small_generator_rl.pt")
    ap.add_argument("--nli-model",
                    default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    ap.add_argument("--nli-threshold", type=float, default=0.5)
    ap.add_argument("--out",
                    default="bench/web_rerun/answer_gen_quality_rl_0_40.json")
    args = ap.parse_args()

    if args.build_probes:
        build_probes_from_squad(args.build_probes)
        return 0

    if args.val_jsonl:
        return eval_val(args)

    if args.probes:
        items = [json.loads(l) for l in open(args.probes) if l.strip()]
        for it in items:
            it.setdefault("slice", "probes")

        def search_factory(item):
            def search(q, t):
                if not item.get("context"):
                    return []
                return [{"url": "https://en.wikipedia.org/wiki/" +
                         str(item.get("title") or "page").replace(" ", "_"),
                         "title": item.get("title") or "source",
                         "snippet": ""}]
            return search

        def fetch_factory(item):
            title = str(item.get("title") or "source")
            ctx = str(item.get("context") or "")

            def fetch(url, t):
                return ("<html><head><title>%s</title></head><body>"
                        "<h1>%s</h1><p>%s</p></body></html>" % (
                            title, title, ctx))
            return fetch
        rows = run_rows(items, search_factory, fetch_factory, args)
        slices = {"probes": rows}
    else:
        import bfcl_v4_official as V4
        from organ.web_answer_generator import project_short  # noqa: F401
        try:
            from organ.web_research import _fetch_page_html
        except ImportError:
            from organ.web_reasoning import _fetch_page_html
        from organ.web_cache import WebCache
        from web_oracle_ablation import _setup
        _setup()
        bf_rows = V4.load_instances(
            V4.dataset_path("web_search_no_snippet", V4.data_dir()))
        cache = WebCache(os.environ["REBAR_WEB_CACHE_DIR"])
        items = []
        for idx in range(args.start, args.end):
            entry = bf_rows[idx]
            items.append({"id": str(idx), "question": V4.V3.user_text(entry),
                          "slice": ("guard" if idx < 20 else
                                    "dev" if idx < 40 else "holdout")})

        def search_factory(item):
            def search(q, t):
                return cache.search(
                    q, False, t,
                    lambda: V4.local_web_search(q, timeout_s=t, snippets=False))
            return search

        def fetch_factory(item):
            def fetch(u, t):
                return cache.fetch(
                    u, t, lambda: _fetch_page_html(u, t))
            return fetch
        rows = run_rows(items, search_factory, fetch_factory, args)
        slices = {}
        for name in ("guard", "dev", "holdout"):
            sub = [r for r in rows if r["slice"] == name]
            if sub:
                slices[name] = sub
        slices["all"] = rows

    summary = {name: summarize(sub, args.nli_threshold)
               for name, sub in slices.items()}
    report = {
        "env": {
            "REBAR_WEB_ANSWER_GENERATOR": os.environ.get("REBAR_WEB_ANSWER_GENERATOR"),
            "REBAR_WEB_ANSWER_GENERATOR_CKPT": args.ckpt,
            "REBAR_WEB_QA_MODEL": os.environ.get("REBAR_WEB_QA_MODEL"),
            "REBAR_WEB_ROI": os.environ.get("REBAR_WEB_ROI"),
            "REBAR_WEB_BHC_TEXT": os.environ.get("REBAR_WEB_BHC_TEXT"),
            "REBAR_WEB_CACHE_DIR": os.environ.get("REBAR_WEB_CACHE_DIR"),
            "nli_model": args.nli_model,
            "nli_threshold": args.nli_threshold,
        },
        "summary": summary,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
