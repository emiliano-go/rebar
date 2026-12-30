"""What an export reports is worded and sourced, and "this list" is the list last read to the person."""
import csv
import os
from pathlib import Path

import pytest

from rebartools import tool_ctl


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    monkeypatch.setenv("REBAR_ATTEST", "enforce")
    return tool_ctl.ToolCtl(user="u", data=str(tmp_path / "data"))


def _rows(reply, data):
    file = next(Path(data).rglob(os.path.basename(reply["downloads"][0]["path"])))
    return list(csv.reader(file.open(newline="")))


def test_a_shown_list_can_be_exported(ctl, tmp_path):
    for q in ("add milk to my shopping list", "add bread to my shopping list", "list my shopping list"):
        ctl.turn(q)
    reply = ctl.turn("export this list as csv")
    assert reply["status"] == "done", reply
    head, *rows = _rows(reply, tmp_path)
    assert {"milk", "bread"} <= {cell for row in rows for cell in row}
    assert not {"owner", "tenant", "created", "updated"} & set(head)      # the store's own notes stay in


def test_a_file_is_exported_under_the_gate(ctl, tmp_path):
    table = tmp_path / "stock.csv"
    table.write_text("part,bin\nbolt,7\nwasher,9\n")
    reply = ctl.turn("export all as csv", files=[("stock.csv", str(table))])
    assert reply["status"] == "done", reply
    assert _rows(reply, tmp_path / "data")[1:] == [["bolt", "7"], ["washer", "9"]]


def test_nothing_to_export_is_said(ctl):
    assert "export" in str(ctl.turn("export this list as csv").get("detail", "")).lower()
