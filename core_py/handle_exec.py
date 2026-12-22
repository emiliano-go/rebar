"""Handle execution: routing, extraction, create and query dispatch
(ToolCtl mixin).

Split into focused mixins under core_py/handle_exec_parts/; this module keeps
the public HandleExecMixin import path.
"""
from core_py.handle_exec_parts.route import RouteMixin
from core_py.handle_exec_parts.create import CreateMixin
from core_py.handle_exec_parts.query import QueryMixin
from core_py.handle_exec_parts.definition import DefinitionMixin
from core_py.safe_bash_turn import SafeBashMixin


class HandleExecMixin(SafeBashMixin, RouteMixin, CreateMixin, QueryMixin,
                      DefinitionMixin):
    """ToolCtl mixin: routing, create, query and definition turns."""
