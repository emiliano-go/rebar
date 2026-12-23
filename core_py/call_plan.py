"""Multi-call planning: required-call completeness, step fusion, loop guard.

A multi-call turn fails in three distinct ways, and each has its own rule here:

* **completeness** - the turn states N argument sets (a list, a repeated
  segment, paired lists under "respectively") but emits fewer calls.  The
  required set is derived from the text and diffed against what was emitted.
* **observation dependency** - two operations may share a step only when the
  second does not need the first's result to choose its arguments.  A call
  whose argument references an earlier call's output is *dependent* and is
  deferred; independent calls are fused into one step.
* **looping** - the same call signature repeated, or a read of an unchanged
  entity, with no new observation.  The guard stops after a bounded number of
  repeats and reports the last useful observation instead.

Everything here is pure: no tool execution, no model, no registry.  Callers
supply already-bound argument dicts and get decisions back.

The implementation is split by concern under ``core_py/call_plan_parts/``
(planning primitives, text/value reading, numeric occurrence pairing, call-set
rebuilding, typed candidate binding); this module keeps the public import path.
"""
from core_py.call_plan_parts.bind import *  # noqa: F401,F403
from core_py.call_plan_parts.common import *  # noqa: F401,F403
from core_py.call_plan_parts.common import _value_fits_base  # noqa: F401
from core_py.call_plan_parts.numerics import *  # noqa: F401,F403
from core_py.call_plan_parts.rebuild import *  # noqa: F401,F403
from core_py.call_plan_parts.rebuild import _anchored_items  # noqa: F401
from core_py.call_plan_parts.text_values import *  # noqa: F401,F403
