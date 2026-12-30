"""Shown some files and asked which: the answer picks one of those, and only that one is read."""
from types import SimpleNamespace

from organ.graph import big_loop as B
from organ.graph import chat_graph, choose_file, elsewhere
from organ.graph.turn_graph import TurnGraph

FILES = ["fees_2025.txt", "fees_2024.txt"]


def past(ended="ambiguous", files=FILES):
    g = TurnGraph()
    asked = g.request("how much is the fee in the fees file?")
    g.add("miss", {"status": ended, "text": "Which?", "value": None, "move": "documents", "data": {"which_file": files}}, "documents", for_=asked)
    return chat_graph.join([{"asked": "how much is the fee in the fees file?", "commits": g.commits}])


def find(text, among):
    fits = [f for f in among if any(w in f for w in text.lower().replace("?", "").split() if w.isdigit())]
    return {"files": fits, "sure": len(fits) == 1, "other": [w for w in text.split() if w in ("weather", "eggs")]}


def test_the_answer_picks_one_of_those_shown():
    read = choose_file.reader(find)
    assert read("the second one", past()).files == ("fees_2024.txt",)
    assert read("the 2025 one", past()).files == ("fees_2025.txt",)


def test_a_message_about_something_else_is_no_choice():
    read = choose_file.reader(find)
    assert read("weather in 2025?", past()) is None
    assert read("the 2023 one", past()) is None
    assert read("the 2025 one", past(files=[])) is None
    assert read("the 2025 one", TurnGraph()) is None


def test_the_earlier_question_is_asked_again_with_that_file_only():
    seen = []

    def documents(part, state):
        seen.append((part, state.files))
        return B.Obs("done", "40 euros", data={"result": {"status": "done"}})
    B.run("the 2025 one", [B.Move("documents", documents)], past=past(), reopen=choose_file.reader(find))
    assert seen == [("how much is the fee in the fees file?", ("fees_2025.txt",))]


def test_what_is_read_is_narrowed_and_put_back():
    from core_py.registry_api import RegistryApiMixin
    docs = {"files": ["/a/x.txt", "/a/y.txt"], "ctx": {"rust_doc_ids": ["1", "2"], "rust_filemap": {"1": "x.txt", "2": "y.txt"}}}
    got = RegistryApiMixin._docs_only(SimpleNamespace(docs=docs), {"y.txt"})
    assert got["files"] == ["/a/y.txt"] and got["ctx"]["rust_doc_ids"] == ["2"] and docs["ctx"]["rust_doc_ids"] == ["1", "2"]


def test_the_place_it_is_asked_in_can_show_the_file_itself():
    assert "find_file" in elsewhere.PLACES["documents"]
