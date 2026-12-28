from organ.grounded.engine import anchors, retrieve


def test_names_codes_and_quotes_are_anchors():
    assert anchors("Which port does the Badife daemon listen on?") == "Badife"
    assert anchors('What does "sealed lot" mean in order B22 for jdbcSession?') == "sealed lot B22 jdbcSession"
    assert anchors("how many days are left?") == ""


def test_anchored_hits_come_first_and_once():
    hits = {"Zed": [("z", "a.txt")], "Where is Zed?": [("x", "b.txt"), ("z", "a.txt")]}
    assert retrieve("Where is Zed?", lambda q, k: hits[q]) == [("z", "a.txt"), ("x", "b.txt")]
