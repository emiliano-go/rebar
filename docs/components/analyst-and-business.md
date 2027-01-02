# Analyst, Business & Verification (`analyst_organ`, `business_report`, `report_verifier`)

**Loop Move:** `analyst_organ` in `tool_system/loop_moves/graph_organs.py`  
**Core Modules:** `organ/graph/analyst_organ.py`, `organ/graph/business_report.py`, `organ/graph/report_verifier.py`, `organ/graph/perturbation_gate.py`

## Capabilities
1. **Tabular Analyst (`analyst_organ.py`):** parses Markdown, CSV, TSV, and whitespace-aligned tables; reconciles multi-table schemas (`reconcile_table_schemas`); selects grounded cells (`select_table_cells`); and computes constrained formulas (`sum`, `mean`, `min`, `max`, `diff`, `ratio`, `pct_change`) deterministically.
2. **Business Reporting (`business_report.py`):** generates auditable SVG charts (bar, line, waterfall), reconciles ledgers (`reconcile_ledger`), and exports verifiable reports (`export_auditable_report`).
3. **Report Verification & Attestation (`report_verifier.py`):** verifies every claim and number against `TurnGraph` via `verify_report_attestation`, sentence-level NLI (`make_sentence_nli_checker`), entity binding, and cross-organ contradiction detection (`detect_cross_organ_contradictions`).
4. **Perturbation Gate (`perturbation_gate.py`):** stress-tests code, math, SQL, and factual claims under controlled perturbations before commit.
