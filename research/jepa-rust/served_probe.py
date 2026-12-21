"""Served path: text -> canonical command via organ.decoder.decode (Rust backend,
canonical grammar, copy gate as the shipped arm provides it).

Run from the Rebar checkout with its .venv so `organ` is importable.
"""
import os
import sys
import time

REBAR = os.environ.get("REBAR_ROOT", "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, REBAR)
sys.path.insert(0, os.path.join(REBAR, "model"))

from organ.decoder import backend, decode  # noqa: E402

MAPPING = [
    ("airplane", "schedule a meeting with Sara on Friday at 10:00"),
    ("automobile", "add car wax to my shopping list"),
    ("bird", "what is on my shopping list"),
    ("cat", "log my insulin dose at noon"),
    ("deer", "i spent 40 dollars on diesel"),
    ("dog", "add a book called The Art of Racing to my reading list"),
    ("frog", "remember that my wifi password is green"),
    ("horse", "what meetings do i have on Monday"),
    ("ship", "how much did i spend this week"),
    ("truck", "mark my bicycle as bought"),
]


def main():
    print(f"# backend={backend()}", file=sys.stderr)
    # Warm up (load checkpoint / Rust library) and keep it out of the timings.
    decode("hello there")
    for ci, (cname, text) in enumerate(MAPPING):
        t0 = time.time()
        got = decode(text)
        ms = 1000 * (time.time() - t0)
        ok = got.strip() == text
        got = got.replace("\t", " ").replace("\n", " ")
        print(f"{ci}\t{cname}\t{text}\t{got}\t{ok}\t{ms:.1f}")


if __name__ == "__main__":
    main()
