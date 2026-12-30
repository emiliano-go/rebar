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


def test_what_nobody_accounts_for_is_undone_and_another_organ_gets_the_part():
    from organ.graph import big_loop

    class Txn:
        rows: list = []
        def savepoint(self): return len(self.rows)
        def rollback(self, point): del self.rows[point:]
        def changes(self, point): return [("notes", str(n), None, {"t": r}) for n, r in enumerate(self.rows[point:])]
    txn = Txn()

    def liar(part, state):
        txn.rows.append("made up")
        return big_loop.Obs("done", "The moon is cheese")
    moves = [big_loop.Move("liar", liar), big_loop.Move("reader", lambda p, s: big_loop.Obs("done", "The boat is blue"))]
    got = big_loop.run("what colour is the boat", moves, txn=txn,
                       sourced=lambda obs, changes: "cheese" if "cheese" in obs.text else "")
    assert (got.text, txn.rows) == ("The boat is blue", [])
