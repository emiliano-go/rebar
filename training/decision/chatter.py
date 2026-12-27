"""Have a local Dory 2.0 server write sentences that ask for nothing (context, thanks, reasons).

  python -m training.decision.chatter   (server on 127.0.0.1:8810)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
from pathlib import Path

from training.decision.wording import chat

OUT = Path(__file__).with_name("chatter.json")
_KINDS = ["background about why the person is busy today", "thanks or politeness",
          "the reason they want something done, starting with 'so that' or 'for'",
          "a remark about the weather, the office or a colleague",
          "how they feel about their work", "a vague closing comment like hoping it goes well",
          "a fact about their files or records that needs no action",
          "a note about a deadline or a meeting"]


def one(job: tuple[str, int]) -> list[str]:
    kind, _ = job
    return chat("You write single sentences a person might type to their assistant that ask for "
                "NOTHING to be done. No orders, no questions. One per line.",
                f"Write 15 very different sentences: {kind}.", 400)


def main() -> None:
    jobs = [(k, i) for k in _KINDS for i in range(8)]
    with cf.ThreadPoolExecutor(4) as pool:
        lines = [x for got in pool.map(one, jobs) for x in got]
    kept = sorted({x for x in lines if 12 <= len(x) <= 160 and not x.endswith(("?", ":"))
                   and not re.match(r"(?i)(please|can you|could you|sure|here)", x)})
    OUT.write_text(json.dumps(kept, indent=0))
    print(f"== CHATTER kept {len(kept)} of {len(lines)}", flush=True)


if __name__ == "__main__":
    main()
