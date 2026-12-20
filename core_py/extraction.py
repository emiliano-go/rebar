"""Typed extraction and resolution (ToolCtl mixin).

Split into focused mixins under core_py/extraction_parts/; this module keeps
the public ExtractionMixin import path.
"""
from core_py.extraction_parts.dates import DatesMixin
from core_py.extraction_parts.values import ValuesMixin
from core_py.extraction_parts.people import PeopleMixin
from core_py.extraction_parts.anchor import AnchorMixin
from core_py.extraction_parts.engine import EngineMixin
from core_py.extraction_parts.resolve import ResolveMixin
from core_py.extraction_parts.world import WorldMixin


class ExtractionMixin(DatesMixin, ValuesMixin, PeopleMixin, AnchorMixin,
                      EngineMixin, ResolveMixin, WorldMixin):
    """ToolCtl mixin: typed extraction and resolution."""
