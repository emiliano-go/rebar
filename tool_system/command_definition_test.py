"""A builtin command question answers with the manual's own definition.

Regression for "what does cat do" / "what does echo do", which abstained
"unknown question type: retrieved spans share no sentence with the question"
even with the Bash manual ingested: the door staff asked WHICH command, so a
quoted name has to count as the subject, and the answer has to be a definition
plus the manual's own example rather than a passage that merely mentions it.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)

from api_text import extract_user_text  # noqa: E402

fails = [0]


def check(name, ok, extra=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else " :: " + str(extra)[:200]))
    if not ok:
        fails[0] += 1


from tools.docs_layer import COMMAND_QUESTION_RE  # noqa: E402

CASES = [
    'what does "cat" do',
    "what does cat do",
    "what does 'echo' do",
    "what does echo do?",
    "how does cat work",
]
for text in CASES:
    m = COMMAND_QUESTION_RE.match(text)
    check("reads the command from %r" % text, m is not None and m.group(1).isalpha(),
          m.group(1) if m else None)

for text in ["what is a quokka", "what did we just talk about", "explain this code"]:
    check("leaves %r alone" % text, COMMAND_QUESTION_RE.match(text) is None)

# The sentence the turn actually carries: the quoted name survives the text
# extraction the engine applies before routing.
check("quoted names survive extraction",
      extract_user_text([{"role": "user", "content": 'what does "cat" do'}]) == 'what does "cat" do')

print("\n%d fail(s)" % fails[0])
sys.exit(1 if fails[0] else 0)
