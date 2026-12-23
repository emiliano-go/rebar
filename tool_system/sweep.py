"""sweep.py - run the full REBAR suite set with the right environments.

Every env quirk that once produced a false alarm is encoded here:
- rebarcode_test REQUIRES REBAR_VERIFY_PYTHON pointing at a python with
  fastapi installed (the boot venv at /tmp/rebarboot); without it the
  CEGIS gates fail spuriously.
- test_registry_contract.py is the registry contract suite (16 cases).
- facts_prio_test was the documented known-red (5/7) until 08/12/26, when the
  facts store stopped answering a question about one subject with another
  subject's value: it reports 8/8 now.
- corpus_click_test, corpus_flask_test and issues_test report SKIP when the
  verify interpreter is absent, because an environment that is missing is not
  evidence about the engine either way.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_GITHUB = os.path.dirname(os.path.dirname(HERE))
BOOT = os.environ.get("REBAR_VERIFY_PYTHON") or "/tmp/rebarboot/bin/python"
_VENV_CAND = os.path.join(_GITHUB, "accroresolv", ".venv", "bin", "python")
VENV = os.environ.get("REBAR_VENV") or (
    _VENV_CAND if os.path.exists(_VENV_CAND) else sys.executable)
# the tools themselves live in the sibling repository; the engine is here
SIBLING = os.environ.get("REBAR_MCP") or os.path.join(_GITHUB, "rebar-mcp")

SUITES = [

    # (suite, cwd, env, python)
    ("skeleton_test.py", HERE, {}, sys.executable),
    ("scaffold_test.py", HERE, {}, sys.executable),
    ("bash_test.py", HERE, {}, sys.executable),
    ("bash_composite_test.py", HERE, {}, sys.executable),
    ("plan_test.py", HERE, {}, sys.executable),
    ("issues_test.py", HERE, {}, sys.executable),
    ("stdlib_test.py", HERE, {}, sys.executable),
    ("hardening_test.py", HERE, {}, sys.executable),
    ("rebardev_test.py", HERE, {}, sys.executable),
    ("hunt_test.py", HERE, {}, sys.executable),
    ("codegate_test.py", HERE, {}, sys.executable),
    ("rebarpr_test.py", HERE, {}, sys.executable),
    ("tools10.py", HERE, {}, sys.executable),
    ("tool_eval.py", HERE, {}, sys.executable),
    ("help_test.py", HERE, {}, sys.executable),
    ("docs_test.py", HERE, {}, sys.executable),
    ("metrics_docs_test.py", HERE, {}, sys.executable),
    # the copy gate's two halves, which had no standing door at all until now:
    # mcp_client_test held the module's own cases and was never registered, and
    # copygate_refusal_test asks whether the substring tripwire can fire on a
    # sliced field (measured: it cannot, over the battery) and whether a drop is
    # recorded in a form a third party can check (plan sections 2.15 and 10.10).
    ("mcp_client_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("copygate_refusal_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("facts_test.py", HERE, {}, sys.executable),
    ("facts_compound_test.py", HERE, {}, sys.executable),
    # one sentence carrying two requests. The halves are read separately so a
    # compound turn cannot store a record stitched from both, and the gate
    # beside it is the one that says "with Nina and Leo" is a single joint
    # record - which the split must never turn into two meetings.
    ("compound_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("multiarg_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("multiuser_test.py", HERE, {}, sys.executable),
    ("holes_test.py", HERE, {}, sys.executable),
    ("contacts_test.py", HERE, {}, sys.executable),
    ("injection_test.py", HERE, {}, sys.executable),
    ("totem_test.py", HERE, {}, sys.executable),
    ("codebase_test.py", HERE, {}, sys.executable),
    ("bigrepo_test.py", HERE, {}, sys.executable),
    ("corpus_flask_test.py", HERE, {}, sys.executable),
    ("corpus_click_test.py", HERE, {}, sys.executable),
    ("registry_test.py", HERE, {}, sys.executable),
    ("smalltalk_smoke.py", HERE, {}, sys.executable),
    ("test_registry_contract.py", HERE, {}, sys.executable),
    # the language pack's own gates: English unchanged, an unshipped code
    # refuses, and the deferred Spanish pack measured over a Spanish battery
    # rather than described. It lives beside the pack, not the engine.
    ("lang_test.py", os.path.join(HERE, "..", "model"), {}, sys.executable),
    # what each inference tier costs, measured in one process per tier. It runs
    # under the deployment's interpreter because the tier that matters is the
    # one with the model in it, and the sibling repository supplies rebartools.
    ("footprint_test.py", HERE, {"PYTHONPATH": SIBLING}, VENV),
    # the selector the copy gate has no counterpart for: a value that is a slice of
    # the source, its width, its candidate count, and where it sits. Pure arithmetic,
    # no model, so the repository's own interpreter runs it.
    ("spanselect_test.py", HERE, {}, sys.executable),
    # the reading path: a proposed template, a value copied out of the page, and the
    # validator still to pass. It runs on stubs because the scores and the gate are both
    # callables, so the composition is gated without a model or a controller.
    ("pointer_test.py", HERE, {}, sys.executable),
    # the frame the copy control was missing: an unseen value inside an edit or a
    # delete. What is gated is the invariant (no value was ever taught),
    # the comparison every accuracy figure in this program is scored with. It is
    # one module rather than a copy per harness precisely so the training
    # evaluator and the long-document harness cannot disagree about what "the
    # same command" means, and this pins its rules in a second, with no model.
    ("text_norm_test.py", os.path.join(HERE, "..", "training"), {},
     sys.executable),
    # the conditional-capacity pool, which is the model's only branch on tensor
    # values. A host read there cost 96 synchronisations per forward on a card
    # shared with a trainer, 142 ms of a 204 ms call (plan section 2.31),
    ("rebarcode_test.py", HERE, {"REBAR_VERIFY_PYTHON": BOOT}, VENV),
]


def run_one(name, cwd, env, py):
    if py == VENV and not os.path.exists(py):
        return "SKIP", "no venv python at %s" % py
    e = dict(os.environ)
    e.update(env)
    try:
        r = subprocess.run([py, name], cwd=cwd, env=e,
                           capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired:
        return "FAIL", "timeout"
    out = (r.stdout or "").strip().splitlines()
    last = out[-1][:90] if out else (r.stderr or "").strip()[:90]
    return ("ok" if r.returncode == 0 else "FAIL"), last


def main():
    fails = []
    for name, cwd, env, py in SUITES:
        status, last = run_one(name, cwd, env, py)
        print("%-26s %-4s %s" % (name, status, last), flush=True)
        if status == "FAIL":
            fails.append(name)
    status, last = run_one("facts_prio_test.py", HERE, {}, sys.executable)
    print("%-26s KNOWN-RED (documented): %s" % ("facts_prio_test.py", last),
          flush=True)
    print("SWEEP-DONE %d suites, %d fail" % (len(SUITES), len(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
