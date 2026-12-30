"""What the engine process reads comes back with its answer, so the reply can be checked."""
from core_py import attest


def test_a_ledger_crosses_and_numbers_keep_the_spelling_they_were_read_in():
    token = attest.start()                      # the engine's side
    attest.read("record", {"title": "gym", "amount": 29.5})
    attest.work(["1200", "29.5", "-"])
    data = attest.packed()
    attest.stop(token)

    token = attest.start()                      # the turn's side
    try:
        attest.read("asked", "take the gym off 1,200")
        attest.unpack(data)
        assert attest.check("1170.5")
        try:
            attest.check("1171.5")
        except attest.Unattested:
            pass
        else:
            raise AssertionError("a figure nobody worked out was let through")
    finally:
        attest.stop(token)
