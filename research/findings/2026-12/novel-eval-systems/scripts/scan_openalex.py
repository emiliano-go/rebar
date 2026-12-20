#!/usr/bin/env python3
"""OpenAlex scan for the novel-eval-systems thread. Appends unique works to
paper_scan_openalex.jsonl, skipping titles already present in paper_scan.jsonl."""
import json, pathlib, re, time, urllib.parse, urllib.request

BASE = pathlib.Path(__file__).resolve().parent.parent
OUT = BASE / "paper_scan_openalex.jsonl"
ARX = BASE / "paper_scan.jsonl"

THEMES = [
 "conformal prediction language model evaluation",
 "conformal risk control",
 "selective prediction abstention calibration",
 "inter-rater agreement evaluation",
 "semantic answer equivalence",
 "benchmark contamination data leakage",
 "McNemar test benchmark comparison",
 "paired bootstrap evaluation",
 "confidence interval benchmark language model",
 "evaluation harness reproducibility",
 "LLM calibration evaluation",
 "uncertainty quantification evaluation",
 "tool calling benchmark",
 "long-context memory benchmark",
 "answer normalization question answering",
 "rubric LLM judge bias",
 "judge agreement human evaluation",
]

def norm(t): return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()

def reconstruct(inv):
    if not inv: return ""
    pos = {}
    for w, idxs in inv.items():
        for i in idxs: pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))

def main():
    seen = set()
    if ARX.exists():
        for line in ARX.open():
            seen.add(norm(json.loads(line)["title"]))
    rows = []
    for q in THEMES:
        url = ("https://api.openalex.org/works?" + urllib.parse.urlencode({
            "search": q, "filter": "from_publication_date:2025-06-01",
            "per-page": 25, "mailto": "research@example.org"}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-scan/1.0"}), timeout=40) as r:
                data = json.load(r)
        except Exception as e:
            print("FAILED", q, e); time.sleep(2); continue
        for w in data.get("results", []):
            t = w.get("title") or ""
            n = norm(t)
            if not t or n in seen: continue
            seen.add(n)
            rows.append({
                "id": w.get("id", "").rsplit("/", 1)[-1],
                "doi": w.get("doi"),
                "title": re.sub(r"\s+", " ", t).strip(),
                "published": (w.get("publication_date") or ""),
                "summary": reconstruct(w.get("abstract_inverted_index"))[:1200],
                "categories": [c.get("display_name") for c in (w.get("concepts") or [])[:4]],
                "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:6]],
                "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                "queries": [q],
            })
        print(f"{len(rows):4d} unique after {q!r}")
        time.sleep(1)
    with OUT.open("w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} OpenAlex works -> {OUT}")

if __name__ == "__main__":
    main()
