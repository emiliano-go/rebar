"""Assert the section 65 table: where the context actually ends.

Re-runs the same interventions the report quotes and compares against the printed
values. If this fails, the prose is stale.

Run:  REBAR_DEV=cpu python verify_s65.py
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xreachtile import build, load_trained, sweep  # noqa: E402

FAIL = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(("PASS " if ok else "FAIL ") + f"{name}: got {got:.6f} want {want:.6f} tol {tol}")
    if not ok:
        FAIL.append(name)


def silent(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def main():
    fresh = build(128)
    one = silent(sweep, fresh, 768, 767, (16, 64, 128, 300, 512, 700, 766))
    check("fresh T=768 d16", one[16], 0.025098, 2e-6)
    check("fresh T=768 d512", one[512], 0.038188, 2e-6)
    check("fresh T=768 d766", one[766], 0.009203, 2e-6)

    four = silent(sweep, fresh, 4096, 4095)
    check("fresh T=4096 d256", four[256], 0.061326, 2e-6)
    check("fresh T=4096 d768", four[768], 0.001919, 2e-6)
    check("fresh T=4096 d1023", four[1023], 0.000043, 2e-6)
    check("fresh T=4096 d1024 carried", four[1024], 0.000006, 2e-6)
    check("fresh T=4096 d1280 exact zero", four[1280], 0.0, 0.0)
    check("fresh T=4096 d2047 exact zero", four[2047], 0.0, 0.0)

    mid = silent(sweep, fresh, 4096, 1500)
    check("fresh read 1500 d512", mid[512], 0.025956, 2e-6)
    check("fresh read 1500 d1280 zero", mid[1280], 0.0, 0.0)

    trained = silent(sweep, load_trained(), 1024, 1023, (128, 200, 300, 512, 768, 1000))
    check("final_ts d128", trained[128], 0.160534, 2e-6)
    check("final_ts d512", trained[512], 0.001638, 2e-6)
    check("final_ts d768", trained[768], 0.000010, 2e-6)

    print()
    if FAIL:
        print(f"{len(FAIL)} FAILED: {FAIL}")
        sys.exit(1)
    print("all checks pass")


if __name__ == "__main__":
    main()
