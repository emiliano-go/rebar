"""One key, one turn, one answer."""
import threading
import time

import pytest

import rebar_ops


def test_together_or_later_one_turn_runs_and_all_get_its_bytes():
    book, ran, got = rebar_ops.Idempotency(), [], []

    def ask():
        hit = book.claim("k", "json")
        if hit is None:
            ran.append(1)
            time.sleep(0.05)
            hit = (200, "t", b"answer %d" % len(ran))
            book.keep("k", *hit)
            book.release("k")
        got.append(hit)
    some = [threading.Thread(target=ask) for _ in range(12)]
    [t.start() for t in some]
    [t.join() for t in some]
    ask()
    assert len(ran) == 1 and set(got) == {(200, "t", b"answer 1")} and len(got) == 13


def test_a_turn_without_an_answer_leaves_the_key_to_the_next():
    book = rebar_ops.Idempotency()
    assert book.claim("k", "json") is None
    book.release("k")
    assert book.claim("k", "json") is None


def test_it_never_runs_again_to_answer_in_another_form_or_while_running():
    book = rebar_ops.Idempotency(wait=0.05)
    book.claim("k", "json")
    for form in ("json", "stream"):
        with pytest.raises(rebar_ops.KeyReused):
            book.claim("k", form)


def test_what_is_held_is_bounded_and_the_oldest_goes_first():
    book = rebar_ops.Idempotency(cap=5, room=1000)
    for n in range(40):
        book.claim(n, "json")
        book.keep(n, 200, "t", b"x" * 300)
    assert book.count() == 3 and book.claim(39, "json") is not None
