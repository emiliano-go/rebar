"""Compatibility shim: every name is re-exported from its submodule."""
import ctypes
import json
import math
import os
import struct
try:
    from .decoder_rs_geometry import ABI_VERSION as ABI_VERSION  # noqa: F401
    from .decoder_rs_geometry import DEFAULT_BAND as DEFAULT_BAND  # noqa: F401
    from .decoder_rs_geometry import DEFAULT_TILE as DEFAULT_TILE  # noqa: F401
    from .decoder_rs_geometry import DEFAULT_WINDOW as DEFAULT_WINDOW  # noqa: F401
    from .decoder_rs_geometry import EOT as EOT  # noqa: F401
    from .decoder_rs_geometry import FEATURE_COPY_GATE as FEATURE_COPY_GATE  # noqa: F401
    from .decoder_rs_geometry import FEATURE_ENGRAM as FEATURE_ENGRAM  # noqa: F401
    from .decoder_rs_geometry import FEATURE_INDEX as FEATURE_INDEX  # noqa: F401
    from .decoder_rs_geometry import FEATURE_INJECTION as FEATURE_INJECTION  # noqa: F401
    from .decoder_rs_geometry import FEATURE_POINTER as FEATURE_POINTER  # noqa: F401
    from .decoder_rs_geometry import FEATURE_SUMMARIES as FEATURE_SUMMARIES  # noqa: F401
    from .decoder_rs_geometry import FEATURE_THINK as FEATURE_THINK  # noqa: F401
    from .decoder_rs_geometry import GEOMETRY_KEYS as GEOMETRY_KEYS  # noqa: F401
    from .decoder_rs_geometry import GEOMETRY_VECTORS as GEOMETRY_VECTORS  # noqa: F401
    from .decoder_rs_geometry import MaskDfa as MaskDfa  # noqa: F401
    from .decoder_rs_geometry import MaskDfaTable as MaskDfaTable  # noqa: F401
    from .decoder_rs_geometry import PrefixStats as PrefixStats  # noqa: F401
    from .decoder_rs_geometry import SampleOpts as SampleOpts  # noqa: F401
    from .decoder_rs_geometry import THINK_MODES as THINK_MODES  # noqa: F401
    from .decoder_rs_geometry import VOCAB as VOCAB  # noqa: F401
    from .decoder_rs_geometry import _UNSET as _UNSET  # noqa: F401
    from .decoder_rs_geometry import _bind as _bind  # noqa: F401
    from .decoder_rs_geometry import _pick_masked as _pick_masked  # noqa: F401
    from .decoder_rs_geometry import _think_args as _think_args  # noqa: F401
    from .decoder_rs_geometry import check_abi as check_abi  # noqa: F401
    from .decoder_rs_geometry import describe as describe  # noqa: F401
    from .decoder_rs_geometry import dumped_geometry as dumped_geometry  # noqa: F401
    from .decoder_rs_geometry import fresh as fresh  # noqa: F401
    from .decoder_rs_geometry import geometry_of as geometry_of  # noqa: F401
    from .decoder_rs_geometry import sidecar_for as sidecar_for  # noqa: F401
    from .decoder_rs_geometry import weights_for as weights_for  # noqa: F401
    from .decoder_rs_runtime import PrefixCache as PrefixCache  # noqa: F401
    from .decoder_rs_runtime import RustDecoder as RustDecoder  # noqa: F401
    from .decoder_rs_runtime import Stepper as Stepper  # noqa: F401
    from .decoder_rs_runtime import load as load  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from decoder_rs_geometry import ABI_VERSION as ABI_VERSION  # noqa: F401
    from decoder_rs_geometry import DEFAULT_BAND as DEFAULT_BAND  # noqa: F401
    from decoder_rs_geometry import DEFAULT_TILE as DEFAULT_TILE  # noqa: F401
    from decoder_rs_geometry import DEFAULT_WINDOW as DEFAULT_WINDOW  # noqa: F401
    from decoder_rs_geometry import EOT as EOT  # noqa: F401
    from decoder_rs_geometry import FEATURE_COPY_GATE as FEATURE_COPY_GATE  # noqa: F401
    from decoder_rs_geometry import FEATURE_ENGRAM as FEATURE_ENGRAM  # noqa: F401
    from decoder_rs_geometry import FEATURE_INDEX as FEATURE_INDEX  # noqa: F401
    from decoder_rs_geometry import FEATURE_INJECTION as FEATURE_INJECTION  # noqa: F401
    from decoder_rs_geometry import FEATURE_POINTER as FEATURE_POINTER  # noqa: F401
    from decoder_rs_geometry import FEATURE_SUMMARIES as FEATURE_SUMMARIES  # noqa: F401
    from decoder_rs_geometry import FEATURE_THINK as FEATURE_THINK  # noqa: F401
    from decoder_rs_geometry import GEOMETRY_KEYS as GEOMETRY_KEYS  # noqa: F401
    from decoder_rs_geometry import GEOMETRY_VECTORS as GEOMETRY_VECTORS  # noqa: F401
    from decoder_rs_geometry import MaskDfa as MaskDfa  # noqa: F401
    from decoder_rs_geometry import MaskDfaTable as MaskDfaTable  # noqa: F401
    from decoder_rs_geometry import PrefixStats as PrefixStats  # noqa: F401
    from decoder_rs_geometry import SampleOpts as SampleOpts  # noqa: F401
    from decoder_rs_geometry import THINK_MODES as THINK_MODES  # noqa: F401
    from decoder_rs_geometry import VOCAB as VOCAB  # noqa: F401
    from decoder_rs_geometry import _UNSET as _UNSET  # noqa: F401
    from decoder_rs_geometry import _bind as _bind  # noqa: F401
    from decoder_rs_geometry import _pick_masked as _pick_masked  # noqa: F401
    from decoder_rs_geometry import _think_args as _think_args  # noqa: F401
    from decoder_rs_geometry import check_abi as check_abi  # noqa: F401
    from decoder_rs_geometry import describe as describe  # noqa: F401
    from decoder_rs_geometry import dumped_geometry as dumped_geometry  # noqa: F401
    from decoder_rs_geometry import fresh as fresh  # noqa: F401
    from decoder_rs_geometry import geometry_of as geometry_of  # noqa: F401
    from decoder_rs_geometry import sidecar_for as sidecar_for  # noqa: F401
    from decoder_rs_geometry import weights_for as weights_for  # noqa: F401
    from decoder_rs_runtime import PrefixCache as PrefixCache  # noqa: F401
    from decoder_rs_runtime import RustDecoder as RustDecoder  # noqa: F401
    from decoder_rs_runtime import Stepper as Stepper  # noqa: F401
    from decoder_rs_runtime import load as load  # noqa: F401
