# Sources

## 2612.21585 - How Many Human Approvals Can an LLM Guardrail Save?
- Date: 2026-12-14 (arXiv:2612.21585)
- URL: https://arxiv.org/abs/2612.21585
- Depth: full text
- Numbers: 1,540 requests, 13 users, 85 days, 24 task types, 335 declined
  (21.8%); strongest model skipped 33.2% of approvals with 13.1% of declined
  requests let through; no-false-negative threshold saved almost no approvals;
  AUC up to 0.73; 9 models from 4 families.
- Quoted: "Using a guardrail to save approvals therefore means choosing how many
  declined requests to let through."

## 2612.26080 - Aggregate Calibration Hides Oversight-Signal Forging
- Date: 2026-12-16 (arXiv:2612.26080)
- URL: https://arxiv.org/abs/2612.26080
- Depth: full text
- Numbers: AgentDojo exfiltration 0/76 clean -> 42/76 poisoned -> 0 defended;
  selective risk in the auto-approved region rises ~4x while aggregate calibration
  stays flat; 8 judges, 3 vendors, CF channel 4%-82% (3 unaffected), retrieval
  83%-92%.
- Quoted: "Oversight systems should therefore audit the adversarial selective risk
  of the region they auto-approve, not only aggregate accuracy or calibration."

## 2611.14864 - When Safety Becomes an Attack Surface
- Date: 2026-11-11 (arXiv:2611.14864)
- URL: https://arxiv.org/abs/2611.14864
- Depth: full text
- Numbers: 51 paired tasks, 3 model families; joint over-abstention up under
  caution-first prompting for all three; verification gains never statistically
  significant over the original prompt; forged labels <= 3 abstentions per model
  vs 14-15 when records required abstention.

## 2612.05236 - Risk-Aware Decision-Making in LLM Agents
- Date: 2026-12-03 (arXiv:2612.05236)
- URL: https://arxiv.org/abs/2612.05236
- Depth: full text
- Numbers: 5 domains, 5 open-weight models; checklist increases unsafe actions for
  3B/7B; best 32B 95.1% paired accuracy, no unsafe action in 144 non-act episodes,
  1.22 invocations/episode; freshness removal -18.1 pp paired accuracy (CI
  excluding zero); stale-evidence outcome accuracy 58.3%; gold labels author-
  determined and not independently validated.
