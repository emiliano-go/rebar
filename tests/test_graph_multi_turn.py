import pytest

from organ.graph.multi_turn import DecisionOrgan, TurnLoop, failure_of, parse_call


class Env:
    def __init__(self):
        self.logged_in = False
        self.ran = []

    def run(self, text):
        self.ran.append(text)
        if text.startswith("login"):
            self.logged_in = True
            return '{"ok": true}'
        if text.startswith("post") and not self.logged_in:
            return '{"error": "not logged in"}'
        return '{"ok": true}'


def test_parse_call_and_failure():
    assert parse_call("fs.mv(source='a', n=2)") == ("fs.mv", {"source": "a", "n": 2})
    assert failure_of('{"error": "nope"}') == "nope"
    assert failure_of("Error during execution: x")
    assert failure_of('{"log": "no error here"}') == ""


def test_retry_after_an_enabling_call():
    env = Env()
    loop = TurnLoop(env.run, "t1")
    loop.call("post(msg='hi')")
    loop.call("login(user='a')")
    assert loop.settle("post hi", DecisionOrgan()) == [["post(msg='hi')"]]
    assert env.ran.count("post(msg='hi')") == 2


def test_fix_built_from_error_then_retry_once():
    env = Env()
    loop = TurnLoop(env.run, "t1")
    loop.call("post(msg='hi')")
    organ = DecisionOrgan(repair=lambda text, result: ["login(user='a')"])
    assert loop.settle("post hi", organ) == [["login(user='a')", "post(msg='hi')"]]
    assert env.ran == ["post(msg='hi')", "login(user='a')", "post(msg='hi')"]


def test_no_evidence_means_no_extra_calls():
    env = Env()
    loop = TurnLoop(env.run, "t1")
    loop.call("read(x=1)")
    assert loop.settle("read", DecisionOrgan(repair=lambda *a: ["login()"])) == []
    assert env.ran == ["read(x=1)"]


def test_continue_runs_a_verified_candidate_once():
    env = Env()
    loop = TurnLoop(env.run, "t1")
    organ = DecisionOrgan(uncovered=lambda r, a: ["list files"],
                          candidates=lambda c: ["ls()"])
    assert loop.settle("list files", organ) == [["ls()"]]
    assert env.ran == ["ls()"]


def test_environment_exception_propagates():
    def boom(text):
        raise KeyError("x")

    with pytest.raises(KeyError):
        TurnLoop(boom, "t1").call("a()")


def test_error_words_that_start_successful_text_are_not_failures():
    assert failure_of("Errors: 0 found") == ""
    assert failure_of("error_count: 0") == ""
    assert failure_of("Error-free build") == ""
    assert failure_of("Error: disk full")
    assert failure_of("Traceback (most recent call last):")
