from organ.grounded import quote


def test_a_line_off_the_question_is_dropped():
    lines = [(0, "The lantern is kept by Martin."), (1, "The toolbox is kept by Martin.")]
    assert quote.distinct("Who keeps the lantern?", lines) == lines[:1]


def test_a_line_that_adds_no_words_is_dropped():
    lines = [(0, "Portuguese is the official language of Brazil."), (1, "Portuguese is the official language.")]
    assert quote.distinct("Which language is official in Brazil?", lines) == lines[:1]


def test_sources_that_disagree_are_both_kept():
    lines = [(0, "Marta must file the amended report."), (1, "Eleanor must file the amended report.")]
    assert quote.distinct("Who must file the amended report?", lines) == lines


def test_lines_of_one_source_are_kept_together():
    lines = [(0, "The lantern is kept by Martin."), (0, "Martin lives in Harbor.")]
    assert quote.distinct("Who keeps the lantern?", lines) == lines
