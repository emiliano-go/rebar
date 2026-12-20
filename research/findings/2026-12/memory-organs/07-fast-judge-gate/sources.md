# Sources - Fast judge gate

## 2609.36059 - Mnemon: Raw Records, Fast Judgments, Slow Thoughts (2026-09-28)
- arXiv: https://arxiv.org/abs/2609.36059
- Section 1: "an LLM plans (System 2), Jev judges (System 1), and rules with
  explicit budgets decide which searches to page or rewrite and what to show."
- Abstract: "Jev separates gold evidence better than two LLMs (AUC 0.942 against
  0.900 and 0.853) and is 3-11 times faster."
- Abstract: "Under one protocol, Mnemon is 7.3 points more accurate than a
  concurrent system that uses the same decision model to organize memory at write
  time."
- Section 3: "the time a turn spends on System 1 work therefore grows with its
  number of waves, not of judgments."

## 2610.34507 - The Price of Scale in Proactive Memory Recall (2026-10-25)
- arXiv: https://arxiv.org/abs/2610.34507
- Abstract: "a similarity threshold tuned to 5% false alarms at N = 8 reaches
  84-100% at N = 2048, across embedding models and for explicit and implicit
  cues, and LoCoMo, whose stores reach N = 256, shows the same growth."
- Abstract: a gate thresholding the best of N independent irrelevant scores at
  false-alarm rate alpha "operates at a per-item false-positive rate of about
  -ln(1-alpha)/N".
- Abstract: "at exactly matched false alarms ... the deployed score ... recalls
  14-26 points more than raw cosine."
- Abstract: "a cue-swap conformal gate ... keeps false alarms at 3-6% on
  LongMemEval at the hit rate of a label-tuned threshold."
- Abstract (bound): "at false-alarm rate alpha it hits at most
  alpha + sqrt(alpha(1-alpha)chi2/N)".

## 2611.40954 - VERNIER (2026-11-30)
- arXiv: https://arxiv.org/abs/2611.40954
- Figure 2: 1.7B LoRA set scorer, 45-54 ms per query, 7.25 GB; 0.22 ms CPU knapsack.

## 2609.37474 - Authority Before Utility (2026-09-26)
- arXiv: https://arxiv.org/abs/2609.37474
- Abstract: rank-normalized compensation is scale-invariant; a fixed finite
  penalty is not.

## Why these papers

They define the gate from three sides: the division of labor between fast
judgments and slow generation (Mnemon), the statistical failure of naive gates as
the store grows and a conformal fix (Price of Scale), and a concrete small model
that achieves a better frontier (VERNIER), plus the non-compensatory authority
requirement from finding 01.
