from organ.graph.schema import check_schema
from organ.graph.tool_schema import standard


def test_foreign_type_names_become_standard():
    got = standard({"type": "dict", "properties": {
        "a": {"type": "String", "default": "x"}, "b": {"type": "ArrayList<Integer>"}, "c": {"type": "any"},
        "d": {"type": "List[float]"}, "e": {"type": "int[]"}}, "required": ["a"]})
    check_schema(got)
    p = got["properties"]
    assert got["type"] == "object" and p["a"] == {"type": "string", "default": "x"}
    assert p["b"] == {"type": "array", "items": {"type": "integer"}}
    assert p["c"] == {"type": "string"} and p["d"]["items"] == {"type": "number"} and p["e"]["items"] == {"type": "integer"}
