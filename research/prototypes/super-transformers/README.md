# super-transformers prototypes

CPU-only probes on the shipped Rebar arm (`models/rebar-intent-v3d.pt`, 3,079,826 parameters) plus the
arXiv harvesting tooling. No training, no benchmark scoring, no model server. Run with the repo venv:

```
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe_checkpoint.py   # budget, routing, sparsity, spectra, int8
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe_lowrank.py      # per-tensor rank-50% sensitivity, routing probs
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe_window.py       # window ablation + expert-off ablation
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe_structure.py    # per-layer RoPE demand + FFN intrinsic dims
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe_copy.py         # copy-draft acceptance upper bound
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe_mbp.py          # 2-byte head recoverability
```

Every result is written to `results/*.json`; `results/probe_report.txt` is the printed summary of the first
probe. Scripts are deterministic (fixed seeds) except the MBP probe's sampling, which uses the model's own
torch RNG.

## Tools (paper corpus)

```
python3 tools/arxiv_harvest.py      # arXiv API -> data/papers.json + data/index.tsv (983 records)
python3 tools/triage.py            # relevance scoring -> data/triage.json + printed top 320
python3 tools/fetch_papers.py ID..  # HTML/PDF -> data/text/<id>.txt + data/digest/<id>.md
python3 tools/shrink_digests.py     # rebuild compact digests from saved text (no network)
python3 tools/gen_papers_read.py    # papers-read.md with explicit depth labels
```

The corpus is metadata plus digests only; no paper text is redistributed.
