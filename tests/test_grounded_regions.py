from organ.grounded.choose import _fits, _reader_regions, _text
from organ.grounded.quote import spans


class _Encoding:
    def __init__(self, n):
        self.ids = list(range(n))


class _Tokenizer:
    def encode(self, question, text):
        return _Encoding(len(question.split()) + len(text.split()))


class _Reader:
    max_length = 14
    tokenizer = _Tokenizer()


def test_reader_regions_never_exceed_budget_and_cover_read_candidates():
    docs = [" ".join(f"sentence {i} has several extra words here." for i in range(12))]
    pool = spans(docs)
    read = list(range(len(pool)))
    regions = _reader_regions("what happened?", docs, pool, read, _Reader())
    assert len(regions) > 1
    for a, b in regions:
        assert _fits(_Reader(), "what happened?", _text("what happened?", docs, pool, a, b))
    for i in read:
        assert any(a <= i <= b for a, b in regions)
