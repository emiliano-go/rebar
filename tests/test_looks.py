from organ.internal.looks import CLOSE_LOOKS, look, sentences


def overlap(question, texts):
    words = set(question.lower().split())
    return [len(words & set(t.lower().rstrip(".").split())) / (1 + len(t.split())) for t in texts]


def test_sentences_keep_their_place():
    text = "One here. Two here!\nThree."
    assert [(text[at:at + len(s)], s) for at, s in sentences(text)] == [
        ("One here.", "One here."), ("Two here!", "Two here!"), ("Three.", "Three.")]


def test_answer_far_down_is_found_and_quoted_verbatim():
    filler = " ".join(f"Note number {i} is about nothing." for i in range(600))
    text = filler + " The gate code is 4417. " + filler
    got = look("what is the gate code", text, scorer=overlap, meaning=None)[0]
    assert got.text == "The gate code is 4417." and text[got.start:].startswith(got.text)


def test_close_looks_are_bounded():
    seen = []

    def counting(question, texts):
        seen.append(len(texts))
        return [0.0] * len(texts)

    look("x", " ".join(f"Line {i}." for i in range(3000)), scorer=counting, meaning=None)
    assert seen[0] == CLOSE_LOOKS


def test_empty_text():
    assert look("x", "  ", scorer=overlap) == []
