"""The request head reads only the outputs its installed weights have; a missing one raises."""
import pytest

from organ.graph import request


def test_read_skips_outputs_the_weights_lack():
    chances = request.read("what is my flight number")
    assert "act" not in chances
    assert set(chances) == {"answer", "own", "asked_out", "referent"}


def test_act_raises_loudly_when_its_output_is_missing():
    with pytest.raises(KeyError, match="act"):
        request.act("tell me the date")


def test_own_and_asked_out_still_answer():
    assert isinstance(request.own("what is my flight number"), bool)
    assert isinstance(request.asked_out("search the web for the weather"), bool)
    assert request.answer("when is my dentist appointment")
