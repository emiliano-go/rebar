"""The serving organ: grammar-constrained picking, span selection, the
pointer-copy and CQ runtimes and the document consumer - everything
between the base architecture (model/) and a particular tool set
(tool_system/). The organ knows models, grammars and spans; it never
imports tool implementations, registries or training data builders.
The rebartools engine composes the organ; a different usecase composes it
with different grammars, templates and weights.

Transitional bootstrap: the moved modules historically imported their
siblings flat (model/ and tool_system/ were on sys.path). Until every
import inside them is package-relative, this package puts its own
directory and model/ on sys.path so those flat imports keep resolving.
Nothing here may import tool_system.
"""
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.dirname(_here)
for _p in (_here, _os.path.join(_root, "model")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
