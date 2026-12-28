"""Global routing banks (Stage 2).

These verb and question-word banks are engine grammar shared by every tool,
so they live with the engine. Per-tool routing vocabulary is NOT here: it
belongs to each tool and is read from its registry entry in rebar-mcp
(`tools_registry.json`) by `tool_system/build_vocab.py`, which writes the
generated `tool_system/fixtures/vocab.json`. Do not edit that artifact by
hand - edit the registry or these banks and rebuild (see
`tool_system/vocab_drift_test.py`).

Duplicate entries in one bank make the build fail. Consent phrases are NOT
here: they belong to the docs flow in `tools/docs_layer.py`.
"""
from __future__ import annotations

# Global ordered verb banks. Order is routing-significant (earliest hit wins),
# so these lists must be preserved verbatim by the generator.
CREATE_VERBS = ["schedule","book","add","create","set up","log","record","remember","file","open","approve","remind","spend","spent","paid","put","toss","grab","blew","took","register","arrange","organise","organize","jot down","note down","make a note","cost me","note that"]
# "rename" is appended (never inserted), so no earlier match changes. Evidence:
# "Renaming a saved contact" was answered with a file-path refusal because no
# edit verb matched and the request fell through to the file lane.
EDIT_VERBS = ["move","reschedule","edit","change","push","update","mark","flag","tick","rename"]
DELETE_VERBS = ["cancel","delete","remove","drop","scratch","forget"]
QUERY_VERBS = ["what","which","show","list","when","how much","how many","who"]
QUESTION_WORDS = ["what","who","when","where","why","how","which","whose"]
