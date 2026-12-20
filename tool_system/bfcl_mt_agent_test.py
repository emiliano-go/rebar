"""Gates for the multi-turn agent's text and ledger primitives.

The environment-backed planning needs bfcl_eval and the official mock APIs,
so this file gates what is pure: clause segmentation, literal reading, call
rendering and the conversation ledger.  Run it like the other tool_system
tests:

    python tool_system/bfcl_mt_agent_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bfcl_mt_agent as A  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        fails += 1


# -- clause segmentation -----------------------------------------------------
gate("sentences split",
     A.split_clauses("First do this. Then do that.") ==
     ["First do this", "do that"],
     A.split_clauses("First do this. Then do that."))
gate("a conjunction before a new request splits",
     len(A.split_clauses(
         "Move the file to temp and create the directory if needed")) == 2,
     A.split_clauses("Move the file to temp and create the directory if needed"))
gate("a conjunction inside an argument list does not split",
     A.split_clauses("Calculate the area with length 7 and breadth 3") ==
     ["Calculate the area with length 7 and breadth 3"],
     A.split_clauses("Calculate the area with length 7 and breadth 3"))
gate("quoted content is never cut",
     A.split_clauses("Write 'one. two and three' into notes.txt") ==
     ["Write 'one. two and three' into notes.txt"],
     A.split_clauses("Write 'one. two and three' into notes.txt"))

# -- literal reading ---------------------------------------------------------
gate("contractions are not quotes",
     A.quoted_literals("It's a smart move to secure 'TeamNotes.txt'") ==
     ["TeamNotes.txt"],
     A.quoted_literals("It's a smart move to secure 'TeamNotes.txt'"))
gate("double and backtick quotes",
     A.quoted_literals('call "alpha" then `beta`') == ["alpha", "beta"])
gate("numbers keep their type",
     A.numbers("set 22 and 0.5 and -3") == [22, 0.5, -3],
     A.numbers("set 22 and 0.5 and -3"))
gate("a sentence is not a file name",
     not A.looks_like_file("Collaboration leads to success. Innovation grows."))
gate("an extension names a file", A.looks_like_file("report.txt"))

# -- call rendering ----------------------------------------------------------
call = A.Call("mv", {"source": "a.pdf", "destination": "temp"})
gate("a call renders as executable text",
     call.render() == "mv(source='a.pdf', destination='temp')", call.render())
parsed = {}
exec("def mv(source, destination):\n    return source, destination", parsed)
gate("a rendered call is executable",
     eval(call.render(), parsed) == ("a.pdf", "temp"))

# -- catalogue ---------------------------------------------------------------
docs = [{"name": "cd", "description": "Change the current working directory.",
         "parameters": {"type": "dict",
                        "properties": {"folder": {"type": "string",
                                                  "description": "folder"}},
                        "required": ["folder"]},
         "_class": "GorillaFileSystem"}]
cat = A.build_catalogue(docs)
gate("the catalogue carries the mock API tag",
     cat["cd"].class_name == "GorillaFileSystem", cat["cd"].class_name)
gate("required parameters are read",
     cat["cd"].required == ["folder"] and cat["cd"].params == ["folder"])

# -- conversation ledger -----------------------------------------------------
facts = A.Facts()
facts.record(1, A.Call("post_tweet", {"content": "hello"}),
             {"tweet_id": 7, "content": "hello"})
facts.record(2, A.Call("wc", {"file_name": "notes.txt"}),
             {"count": 9, "type": "words"})
gate("an id is remembered", facts.get("tweet_id") == 7, facts.last)
gate("a count is remembered", facts.get("count") == 9)
gate("the last file argument is remembered", facts.get("file") == "notes.txt")

# -- fragment merging --------------------------------------------------------
gate("a naming fragment rejoins its request",
     A._merge_fragments(["generate a new directory in the workspace",
                         "It's name should be academic_hub"]) ==
     ["generate a new directory in the workspace, It's name should be "
      "academic_hub"])
gate("unrelated chatter is not merged",
     A._merge_fragments(["It's getting late here", "Create a file"]) ==
     ["It's getting late here", "Create a file"])

print()
print("FAILURES", fails)
sys.exit(1 if fails else 0)
