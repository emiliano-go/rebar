"""Hierarchical document composition (small-to-big), Rust core.

The compose core (sentence splitting, conclusion lift, merge
grounding, assembly) lives in core-rs (rb_compose_plan /
rb_compose_assemble). This module only marshals the outline
(sections -> titles/paragraphs with topic starts), calls the model
once per topic boundary to draft a merge paragraph, and hands the
results back for grounded assembly. The Rust library is required:
there is no Python composition path.
"""
import os
from array import array

_EOT = 256
_LIB = None
_LIB_TRIED = False
# Merge paragraphs are independent drafts; a small pool overlaps their
# prefill and generation. The decoder serializes itself with its own lock,
# so this is a cap on concurrency, not a promise of it.
_MERGE_WORKERS = 4


def _fastpath_lib():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(os.path.dirname(here), "core-rs", "target",
                          "release", "librebar_core.so"),
             os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            _U32 = ctypes.POINTER(ctypes.c_uint32)
            _SZ = ctypes.c_size_t
            lib.rb_compose_plan.restype = ctypes.c_int
            lib.rb_compose_plan.argtypes = [
                _U32, _SZ, _U32, _SZ, _U32, _SZ, _U32, _SZ,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(_U32), ctypes.POINTER(_U32),
                ctypes.POINTER(_SZ)]
            lib.rb_compose_assemble.restype = ctypes.c_int
            lib.rb_compose_assemble.argtypes = [
                _U32, _SZ, _U32, _SZ, _U32, _SZ, _U32, _SZ,
                ctypes.POINTER(ctypes.c_uint8),
                _U32, _SZ, _U32, _SZ,
                ctypes.POINTER(_U32), ctypes.POINTER(_SZ)]
            lib.rb_free_u32.restype = None
            lib.rb_free_u32.argtypes = [_U32, _SZ]
            _LIB = lib
            return lib
        except Exception:
            continue
    return None


def _pack(strings):
    import ctypes
    data = array("I")
    lens = []
    for s in strings:
        a = array("I")
        a.frombytes(s.encode("utf-32-le"))
        data.extend(a)
        lens.append(len(a))
    return ((ctypes.c_uint32 * len(data))(*data),
            (ctypes.c_uint32 * len(lens))(*lens))


def _unpack(lib, buf_ptr, offs_ptr, n_strings):
    import ctypes
    total = 0
    try:
        offs = ctypes.cast(
            offs_ptr, ctypes.POINTER(ctypes.c_uint32 * (n_strings + 1))).contents
        total = offs[-1] if n_strings else 0
        cps = ctypes.cast(
            buf_ptr, ctypes.POINTER(ctypes.c_uint32 * total)).contents \
            if total else ()
        return [array("I", cps[offs[i]:offs[i + 1]]).tobytes()
                .decode("utf-32-le") for i in range(n_strings)]
    finally:
        lib.rb_free_u32(buf_ptr, total)
        lib.rb_free_u32(offs_ptr, n_strings + 1)


def _default_generate(prompt_text):
    return _default_generate_many([prompt_text])[0]


def _default_generate_many(prompt_texts):
    """Draft every merge paragraph through one shared-prefix decode.

    The merge prompts differ only after the common instruction head, so the
    decoder prefills that head once (decode_prompts) instead of once per
    section.
    """
    try:
        from .decoder import available, decode_prompts, runnable
        if not available() or not runnable():
            return [None] * len(prompt_texts)
        ids = [[_EOT] + list(bytes(t, "utf-8")) for t in prompt_texts]
        return decode_prompts(ids, max_new=220)
    except Exception:
        return [None] * len(prompt_texts)


def _draft_merges(prompts, generate):
    """Draft every merge prompt, preserving prompt order.

    A failure in one draft yields an empty merge for that prompt only, the
    same degradation the sequential loop had; the other drafts and the
    assembly order are untouched."""
    def one(prompt):
        try:
            return generate(prompt) or ""
        except Exception:
            return ""

    if len(prompts) < 2:
        return [one(p) for p in prompts]
    from concurrent.futures import ThreadPoolExecutor
    workers = min(_MERGE_WORKERS, len(prompts))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, prompts))


def compose_sections(sections, generate=None):
    """[(heading, [paragraph, ...]), ...] -> composed document.

    `generate(prompt_text) -> str | None` drafts each merge paragraph;
    defaults to the intent decoder when runnable."""
    topics = []
    for heading, paras in sections:
        keep = [p for p in paras if p and p.strip()]
        if keep:
            topics.append((heading or "", keep))
    if not topics:
        return ""
    lib = _fastpath_lib()
    if lib is None:
        raise RuntimeError(
            "compose_sections requires the core-rs library "
            "(rb_compose_plan/rb_compose_assemble): build core-rs "
            "(cargo build --release --manifest-path core-rs/Cargo.toml) "
            "or point REBAR_FASTPATH_LIB at librebar_core.so")
    import ctypes
    titles = [h for h, _ in topics]
    paras = [p for _, ps in topics for p in ps]
    starts = bytearray()
    for _, ps in topics:
        starts += b"\x01" + b"\x00" * (len(ps) - 1)
    t_cp, t_lens = _pack(titles)
    p_cp, p_lens = _pack(paras)
    st_arr = (ctypes.c_uint8 * len(starts))(*starts)
    out_buf = ctypes.POINTER(ctypes.c_uint32)()
    out_offs = ctypes.POINTER(ctypes.c_uint32)()
    out_len = ctypes.c_size_t(0)
    rc = lib.rb_compose_plan(
        t_cp, len(t_cp), t_lens, len(titles),
        p_cp, len(p_cp), p_lens, len(paras), st_arr,
        ctypes.byref(out_buf), ctypes.byref(out_offs), ctypes.byref(out_len))
    if rc != 0:
        raise RuntimeError("rb_compose_plan failed (rc=%d)" % rc)
    nt = len(topics)
    strings = _unpack(lib, out_buf, out_offs, out_len.value)
    prompts = strings[2 * nt:]
    if generate is None:
        merges = [m or "" for m in _default_generate_many(prompts)]
    else:
        merges = []
        for prompt in prompts:
            try:
                merges.append(generate(prompt) or "")
            except Exception:
                merges.append("")
    m_cp, m_lens = _pack(merges)
    doc_buf = ctypes.POINTER(ctypes.c_uint32)()
    doc_len = ctypes.c_size_t(0)
    rc = lib.rb_compose_assemble(
        t_cp, len(t_cp), t_lens, len(titles),
        p_cp, len(p_cp), p_lens, len(paras), st_arr,
        m_cp, len(m_cp), m_lens, len(merges),
        ctypes.byref(doc_buf), ctypes.byref(doc_len))
    if rc != 0:
        raise RuntimeError("rb_compose_assemble failed (rc=%d)" % rc)
    try:
        cps = ctypes.cast(
            doc_buf, ctypes.POINTER(ctypes.c_uint32 * doc_len.value)).contents \
            if doc_len.value else ()
        return array("I", cps).tobytes().decode("utf-32-le")
    finally:
        lib.rb_free_u32(doc_buf, doc_len.value)
