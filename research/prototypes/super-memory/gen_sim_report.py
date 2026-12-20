#!/usr/bin/env python3
"""Render simulations.md from simulation-results.json."""
import json
from pathlib import Path

RES = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/simulation-results.json")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/simulations.md")


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    r = json.loads(RES.read_text())
    parts = [
        "# Simulations - super-memory findings",
        "",
        "CPU-only, numpy, deterministic seed 20261220. These are generative toys that test the",
        "shape of a claim (a crossover, an ordering, an information loss), not Rebar effect sizes.",
        "Code: `research/prototypes/super-memory/sim_memory.py`. Raw numbers:",
        "`simulation-results.json`.",
        "",
        "## A. Evidence admission gates",
        "",
        "Gold record plus nine distractors per query; a quarter of queries contain a",
        "high-relevance but inadmissible/stale distractor. Label noise flips authority,",
        "admissibility and validity fields. `fallback` answers from the best remaining record",
        "when every gate rejects; `abstain` returns nothing instead.",
        "",
        table(
            ["label noise", "relevance acc", "admissibility acc", "all gates + fallback acc",
             "all gates + abstain acc", "abstain coverage", "gold retained"],
            [[f"{x['label_noise']:.2f}", f"{x['relevance_acc']:.3f}", f"{x['admissibility_acc']:.3f}",
              f"{x['all_gates_fallback_acc']:.3f}", f"{x['all_gates_abstain_acc']:.3f}",
              f"{x['all_gates_abstain_cov']:.3f}", f"{x['gold_retained']:.3f}"] for x in r["admission"]],
        ),
        "",
        "- Relevance-only is the worst policy at every noise level (.273). Admissibility alone",
        "  reaches .755 because the tempting distractor is usually inadmissible.",
        "- The full gate set with fallback is *worse* than admissibility alone (.442): a gate",
        "  that cannot abstain is forced to answer from a bad pool.",
        "- Abstention converts precision into selective accuracy (.895) but covers only .494 and",
        "  retains .459 of gold. At 30% label noise coverage falls to .308 and selective accuracy",
        "  to .689. The gate's value is bounded by eligibility precision and by the coverage the",
        "  benchmark will tolerate.",
        "- Authority-only is weak here (.30): when most records have medium/high authority, the",
        "  authority gate does not separate them. This is why admissibility and currency are",
        "  separate predicates rather than one authority score.",
        "",
        "## B. Clock/aspect preservation",
        "",
        "Same event stream to every writer; every reader sees the same 5% dropped records and 3%",
        "corrupted values. `flat` keeps arrival order and the latest value only; `no aspect`",
        "keeps event time and intervals; `clock` keeps event time, intervals and aspect.",
        "Queries: current value, duration, distinct count, value before a time.",
        "",
        table(
            ["temporary events", "out of order", "flat acc", "no-aspect acc", "clock acc"],
            [[f"{x['p_temporary']:.1f}", f"{x['out_of_order']:.1f}", f"{x['flat_acc']:.3f}",
              f"{x['no_aspect_acc']:.3f}", f"{x['clock_acc']:.3f}"] for x in r["clocks"]],
        ),
        "",
        "- Keeping event time and intervals is worth ~25-34 points over arrival-order storage.",
        "- Keeping aspect on top is worth another 18-22 points, and the gap grows with the share",
        "  of temporary events (no-aspect stays ~.69 while clock falls from .91 to .87; flat falls",
        "  from .46 to .34).",
        "- Out-of-order ingestion had no measurable effect in this design. That is a negative",
        "  result: the manipulated variable that matters is aspect, not arrival order.",
        "",
        "## C. Plan-compiled execution vs direct reading",
        "",
        "A question needs `k` conditions. The direct reader recalls each condition with p=.85 and",
        "when it misses one, guesses a plausible wrong answer 70% of the time. The plan compiler",
        "extracts each condition with accuracy q; validation rejects invalid plans (abstain).",
        "`plan no validation` executes the same plan without the rejection check.",
        "",
        table(
            ["conditions", "extract acc", "direct acc", "direct wrong", "plan acc", "plan abstain",
             "plan-no-validation wrong"],
            [[x["conditions"], f"{x['extract_acc']:.2f}", f"{x['direct_acc']:.3f}", f"{x['direct_wrong']:.3f}",
              f"{x['plan_acc']:.3f}", f"{x['plan_abstain']:.3f}", f"{x['plan_noval_wrong']:.3f}"] for x in r["plan"]],
        ),
        "",
        "- At q=.90 and q=.97 the plan wins accuracy at every condition count (at q=.90: .90",
        "  vs .85 at k=1, .53 vs .38 at k=6). At q=.75 it loses at every count and becomes an",
        "  abstention machine (.25-.82 abstention).",
        "- Validation is what buys the zero wrong-answer rate; without it the plan's wrong rate is",
        "  still below the direct reader's at high q, but no longer zero.",
        "- The crossover is the falsifiable part: measure condition-extraction accuracy on Rebar",
        "  before building the executor.",
        "",
        "## D. Answer-act policy",
        "",
        "Cases are answerable, conflicted (no unique answer) or unanswerable. Forced answering",
        "always emits the top candidate; threshold abstains below confidence .45; the four-act",
        "policy answers, updates, clarifies or abstains by preconditions. Utility: correct +1,",
        "wrong -1, abstain 0; a lenient judge adds .2 for clarify and .5 for clarifying a true",
        "conflict.",
        "",
        table(
            ["conflict rate", "judge", "force util", "threshold util", "four-act util",
             "force wrong", "four-act wrong"],
            [[f"{x['conflict_rate']:.2f}", x["judge"], f"{x['force_utility']:.3f}", f"{x['threshold_utility']:.3f}",
              f"{x['four_act_utility']:.3f}", f"{x['force_wrong']:.3f}", f"{x['four_act_wrong']:.3f}"] for x in r["actions"]],
        ),
        "",
        "- With genuinely unresolved conflicts, four-act wins on utility (.24-.45 vs -.04-.31 for",
        "  forced answering) and cuts the wrong-answer rate to .12-.18 from .34-.52.",
        "- The first version of this simulation, where conflicted cases were still usually",
        "  answerable by one value, had forced answering winning at every conflict rate. The",
        "  boundary condition is conflict solvability: the action policy helps only when forcing a",
        "  single answer is usually wrong. That must be measured on Rebar's rows, not assumed.",
        "- Under exact match the clarification credit disappears; the policy's advantage shrinks",
        "  or reverses. This is why C4/C10 predictions are judge-dependent.",
        "",
        "## What the simulations do not show",
        "",
        "- No Rebar model, reader, retrieval index or LongMemEval row was used.",
        "- Noise models and utility weights are assumed, not estimated from Rebar.",
        "- The admission labels are synthetic; the plan executor is idealized; the clock readers",
        "  are rules. The results transfer as orderings and crossovers, not as effect sizes.",
        "",
    ]
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
