"""The web cache lives in core_py (serving code may not import organs); old imports keep working."""
from core_py.web_cache import WebCache, frozen

__all__ = ["WebCache", "frozen"]
