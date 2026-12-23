import tempfile
from pathlib import Path

from tool_system.rebar_code import _near_clone_findings


def test_near_clone_report_is_advisory():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a = root / "a.py"
        b = root / "b.py"
        c = root / "c.py"
        body = "\n".join(
            "def f%d(x):\n    if x:\n        return x + %d\n    return [i for i in range(%d)]"
            % (i, i, i) for i in range(8))
        a.write_text(body)
        b.write_text(body.replace("return x +", "return x -"))
        c.write_text("def unrelated(y):\n    return {'k': y}\n")
        found = _near_clone_findings(str(a), [str(b), str(c)])
        assert found and found[0]["code"] == "near-clone"
        assert "b.py" in found[0]["message"]
