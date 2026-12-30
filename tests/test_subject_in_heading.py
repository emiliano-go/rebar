"""A quoted line that does not repeat the name asked about still answers when the file's title or
the heading above the line names it. A name in neither is still refused."""
from organ.grounded.decision import Citation
from organ.grounded.reply import missing_subject

DOC = "# Harbour ferry timetable\n\nThe boat leaves at nine each morning.\n"
BODY = "The boat leaves at nine each morning."


def _evidence(doc=DOC, body=BODY):
    at = doc.index(body)
    return [Citation("0", at, at + len(body), body)]


def test_a_name_in_the_heading_above_the_line_counts():
    assert missing_subject("When does the Harbour ferry leave?", BODY, [DOC], ["timetable.md"], _evidence()) == []


def test_a_name_in_the_file_title_counts():
    doc = "The boat leaves at nine each morning.\n"
    assert missing_subject("When does the Harbour ferry leave?", BODY, [doc], ["Harbour ferry timetable"],
                           _evidence(doc)) == []


def test_a_name_in_neither_the_line_nor_its_heading_is_still_refused():
    absent = missing_subject("When does the Lighthouse ferry leave?", BODY, [DOC], ["timetable.md"], _evidence())
    assert "Lighthouse" in absent
