from tool_system.web_fetch import LONG_QUERY, _attempt_queries, _long_queries

LONG = ('The museum in Porto opened a new wing in 1987 to house its ceramics. In that year a '
        'catalogue titled "Blue Tiles" listed every donor. Which family donated the largest set?')


def test_short_question_is_unchanged():
    assert _long_queries("Who wrote Dom Casmurro?") == []


def test_long_question_gets_short_queries_first_and_keeps_the_original():
    queries = _long_queries(LONG)
    assert queries and all(len(q.split()) <= 14 for q in queries)
    assert "Blue Tiles" in queries[0] and "Porto" in queries[0]
    ordered = _attempt_queries(LONG, "general", "", "en")
    assert ordered[: len(queries)] == queries and LONG in ordered
    assert len(LONG.split()) > LONG_QUERY
