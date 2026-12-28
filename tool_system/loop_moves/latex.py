"""LaTeX from a file, a picture or source in the message."""
from __future__ import annotations

import os
import time
from pathlib import Path

from organ.graph.big_loop import Move, Obs

from .base import Turn

def _latex_obs(got: dict) -> Obs:
    """The LaTeX organ's result as an observation: what compiled, where it is, and the source."""
    lines = [got["text"], *got["produced"]]
    for path in got["produced"]:
        if path.endswith(".tex") and os.path.getsize(path) <= 4000:
            lines.append("```latex\n%s```" % Path(path).read_text(encoding="utf-8"))
    status = {"done": "done", "missing": "missing"}.get(got["status"], "failed")
    return Obs(status, "\n".join(lines), data={"trace": "LaTeX: %s" % got["status"]})


def moves(turn: Turn) -> dict[str, Move]:
    def latex(part, state):
        from organ.latex import turn as latex_turn
        if not turn.from_user or not latex_turn.asks(part):
            return None
        from api_core import FILE_HANDLE_RE, verified_file_handles
        uploads = os.path.join(str(turn.ctl.data), ".uploads")
        files, refused, temporary = verified_file_handles(part, uploads)
        temporary = list(temporary)
        try:
            if refused:
                return Obs("failed", "; ".join("%s: %s" % pair for pair in refused[:3]), data={"trace": "LaTeX: refused"})
            pictures = latex_turn.pictures(turn.images, uploads)
            temporary += pictures
            paths = [path for _, path in files] + pictures
            source = None if paths else latex_turn.body(FILE_HANDLE_RE.sub("", part).strip())
            if not paths and source is None:
                return None
            from organ.latex.organ import run
            out = os.path.join(str(turn.ctl.data), "latex", time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex())
            return _latex_obs(run(source, paths, out))
        finally:
            for path in temporary:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    return {"latex": Move("latex", latex)}
