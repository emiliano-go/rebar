"""The engine decomposition contract.

tool_ctl.py used to be one 10k-line file. The surface sections now live in
mixin modules (docs, plan, databases, research) over a shared constants
module, and rebar_api.render dispatches to per-branch helpers. These gates
hold the seams: the mixins are really in the MRO, the shared constants are
the same objects the engine module exposes (one source, not copies), the
vocabulary boundary has one definition, and render still answers through
its branches.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "model"))

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:140]))
    if not cond:
        fails += 1


import rebartools.tool_ctl as tool_ctl  # noqa: E402
from rebartools import shared  # noqa: E402
from rebartools.db_cmd import DbMixin  # noqa: E402
from rebartools.docs_layer import DocsMixin  # noqa: E402
from rebartools.plan_layer import PlanMixin  # noqa: E402
from rebartools.research_cmd import ResearchMixin  # noqa: E402
from rebartools.calculator_cmd import CalculatorMixin  # noqa: E402

bases = [b.__name__ for b in tool_ctl.ToolCtl.__bases__]
gate("ToolCtl is composed of the surface mixins",
     bases == ["DocsMixin", "PlanMixin", "DbMixin", "CurrencyMixin",
               "CalculatorMixin", "ResearchMixin", "CrudMixin",
               "ExtractionMixin", "RoutingMixin", "LearningMixin",
               "RoutinesMixin", "JobsMixin", "LearnCmdMixin",
               "HandleCoreMixin", "RegistryApiMixin", "FallbackMixin",
               "HandleGatesMixin", "HandleExecMixin", "WordbanksMixin",
               "HookRegistryMixin", "GoalReconcileMixin",
               "ElaborationMixin"], bases)
for mixin, meth in ((DocsMixin, "_docs_answer"), (PlanMixin, "_plan_turn"),
                    (DbMixin, "_database_command"),
                    (ResearchMixin, "_research_command"),
                    (CalculatorMixin, "_calculator_command")):
    gate("%s carries %s" % (mixin.__name__, meth),
         callable(getattr(mixin, meth, None)))
gate("shared specs are the engine's specs (same object, one source)",
     tool_ctl.BUILTIN_SPECS is shared.BUILTIN_SPECS)
gate("the sentinel is shared, not copied",
     tool_ctl._ABSENT is shared._ABSENT)

from constants import EOT  # noqa: E402
import intent_decoder  # noqa: E402
import slot_extractor  # noqa: E402
gate("the vocabulary boundary has one definition",
     intent_decoder.EOT == EOT == slot_extractor.EOT == 256,
     (intent_decoder.EOT, slot_extractor.EOT))

import rebar_api  # noqa: E402
helpers = [n for n in dir(rebar_api) if n.startswith("_render_b")]
gate("render dispatches to per-branch helpers", len(helpers) >= 20, len(helpers))
gate("rendered smalltalk still renders", rebar_api.render(
    {"status": "smalltalk", "reply": "hi"}) == "hi")
gate("rendered abstain still renders a refusal", bool(rebar_api.render(
    {"status": "abstain", "reason": "no_tool"})))

import tempfile as _tf
_ctl = tool_ctl.ToolCtl(user="mixins", data=_tf.mkdtemp(prefix="mixins_"))
gate("ToolCtl satisfies the system engine protocol",
     all(hasattr(_ctl, m) for m in ("handle", "register_tool",
                                    "unregister_tool"))
     and isinstance(_ctl.registry, dict) and isinstance(_ctl.tools, dict)
     and isinstance(_ctl.user, str) and isinstance(_ctl.data, str), _ctl)

print("MIXINS-DONE fails=%d" % fails)
sys.exit(0 if fails == 0 else 1)
