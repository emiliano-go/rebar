"""A field type is read by `ex_<type>`, looked up by name at run time: a cleanup that
searches for callers does not see these."""
from core_py.extraction_parts.people import PeopleMixin
from core_py.extraction_parts.values import ValuesMixin


def test_the_readers_reached_by_name_exist():
    assert ValuesMixin().ex_value("remember that my sister is Maria") == "Maria"
    assert PeopleMixin().ex_place("lunch in Leeds on friday") is not None
