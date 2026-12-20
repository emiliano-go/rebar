# Sources

## 2610.00583 - Worse Together: How Performance Breaks Down in Multi-User Multi-Agent Teams
- Authors: Sahan Paliskara, Nattaput Namchittai, Andrew Lampinen (Independent / Stanford / Anthropic).
- Date: arXiv:2610.00583, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.00583
- Exact claims: "Teams deliver worse group outcomes than the coordinator in every
  environment: without a channel, they completely collapse in two environments, and
  even with one, coordination overhead creates substantial gaps"; "in the personal
  assistant environment, the coordinator fulfills a targeted user request about
  twice as often as teams"; "five frontier models and 77 scenarios in four
  environments"; mitigations "such as a team lead, explicit procedural instructions,
  and a platform check that makes an agent read its peers' messages before
  committing".

## 2604.11465 - Three Roles, One Model
- Authors: S. Aaron McClendon, Jorge Gallego-Feliciano, Stavros Zervoudakis, Antonios Saravanos
  (Aimpoint Digital Labs / NYU).
- Date: arXiv:2604.11465, submitted 2026-04.
- URL: https://arxiv.org/abs/2604.11465
- Exact numbers: "the raw model achieves just 5.4% (FP16) and 3.0% (AWQ) task goal
  completion"; scaffolding yields "8.9% (FP16) and 5.9% (AWQ)"; difficulty-1 tasks
  "15.8% -> 26.3% FP16; 5.3% -> 14.0% AWQ"; "scaffolded 8B model surpasses
  DeepSeek-Coder 33B Instruct (7.1%)"; AppWorld has "nine interconnected
  applications and 457 API endpoints".

## 2602.04101 - Interfaze: The Future of AI is built on Task-Specific Small Models
- Authors: Harsha Vardhan Khurdula, Vineet Agarwal, Yoeven D Khemlani (JigsawStack).
- Date: arXiv:2602.04101, submitted 2026-02.
- URL: https://arxiv.org/abs/2602.04101
- Exact numbers (abstract): "70.7% on OCRBench v2, 85.7% on olmOCR, 82.1% on
  RefCOCO, a 2.4% word error rate on VoxPopuli, 52.9% on Spider-2.0-Lite, 92.4% on
  GPQA-Diamond, 90.9% on MMMLU, 71.1% on MMMU-Pro, and 80.5% value accuracy on the
  Structured Output Benchmark (SOB)".
- Quoted: "fuses task-specific deep neural networks (CNNs and DNNs) directly into a
  transformer decoder through a shared embedding space"; "The raw specialist
  metadata (bounding boxes, confidence scores, timestamps) is preserved and returned
  alongside the answer as precontext."
