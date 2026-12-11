"""Prompt rendering for schema-conditioned decode (decoder plan M1).

Pure functions: candidate tool specs in, prompt bytes out. The organ
knows the format; which specs are candidates is the deployment's
routing decision. Rendering is deliberately terse - at byte level
every schema byte is compute, and the top-5 candidate budget in the
plan is ~600 bytes total:

    @orders(create,edit,delete,query;title:keyword,customer:person,amount:money@amount,due:date@due,done:boolean)

A field's anchor (the phrase that introduces its value in the
canonical sentence, from the spec's phrasing table) rides after '@'
when the spec declares one. Headline fields (item/title) render
bare: the canonical lead already names them.
"""
import re

from .decoder import TOOL_PREFIX

EOT = 256


def render_spec(spec):
    """One compact spec line (no trailing newline)."""
    fields = []
    anchors = {}
    for entry in spec.get("phrasing") or []:
        if isinstance(entry, (list, tuple)) and len(entry) > 1 \
                and isinstance(entry[1], dict):
            anchors = entry[1]
            break
    for fname, ftype in (spec.get("fields") or {}).items():
        anchor = anchors.get(fname)
        word = anchor.split("{v}")[0].strip() if anchor else ""
        if word:
            fields.append("%s:%s@%s" % (fname, ftype, word))
        else:
            fields.append("%s:%s" % (fname, ftype))
    actions = ",".join(spec.get("actions") or [])
    return "@%s(%s;%s)" % (spec["name"], actions, ",".join(fields))


def render_specs(specs):
    """All candidate specs, one per line."""
    return "\n".join(render_spec(s) for s in specs)


def build_prompt(query, specs=(), facts=None):
    """[EOT] facts? tools? query TOOL_PREFIX as byte ids.

    facts is a system-facts line ("date: ...; locale: ...") or None;
    specs is the candidate subset the deployment routed to (empty
    renders no tools block - the v1 prompt shape)."""
    parts = [[EOT]]
    if facts:
        parts.append(list(facts.encode("utf-8")) + [10])
    if specs:
        parts.append(list(render_specs(specs).encode("utf-8")) + [10])
    parts.append(list((query or "").strip().encode("utf-8")))
    parts.append(list(TOOL_PREFIX))
    out = []
    for p in parts:
        out += p
    return out
