"""The Session stamp: one thread per conversation, whatever opens it.

Covers the halves that make a harness conversation addressable by the local
engine: the trailing `[rebar-session:<id>]` marker is metadata (never a
request), and the served class turns it into the session id its memory lane
reads and writes.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)

from api_text import extract_user_text, session_id_of  # noqa: E402

fails = [0]


def check(name, ok, extra=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else " :: " + str(extra)[:160]))
    if not ok:
        fails[0] += 1


STAMPED = [{"role": "system", "content": "sys"},
           {"role": "user", "content": "the second one\n[rebar-session:session-abc]"}]

text = extract_user_text(STAMPED)
check("a stamped turn answers its text, not its metadata",
      text == "the second one", repr(text))
check("the session id is read from the stamp",
      session_id_of(STAMPED) == "session-abc", session_id_of(STAMPED))

plain = [{"role": "user", "content": "plain ask"}]
check("an unstamped turn is unchanged",
      extract_user_text(plain) == "plain ask", extract_user_text(plain))
check("an unstamped turn carries no session id",
      session_id_of(plain) is None, session_id_of(plain))

wrapped = [{"role": "user", "content": "[rebar-session:s9]\nadd milk to my list"}]
check("a stamp on its own line is not the request",
      extract_user_text(wrapped) == "[rebar-session:s9]\nadd milk to my list",
      "stamp is trailing-only by contract; a leading one stays literal")

turn_like = [{"role": "system", "content": "sys\n[rebar-session:s3]"},
             {"role": "user", "content": "what did we just talk about"}]
check("a system-carried stamp resolves the session",
      session_id_of(turn_like) == "s3", session_id_of(turn_like))
check("a system-carried stamp never reaches the user text",
      extract_user_text(turn_like) == "what did we just talk about",
      extract_user_text(turn_like))

print("\n%d fail(s)" % fails[0])
sys.exit(1 if fails[0] else 0)
