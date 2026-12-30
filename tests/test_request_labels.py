"""The request head never labels its own training: training/request reads no organ.graph.scope."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "training" / "request"


def test_training_does_not_import_the_served_scope_module():
    for path in ROOT.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                assert "organ.graph.scope" not in name, f"{path.name} imports {name}"
