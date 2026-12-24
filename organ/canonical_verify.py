"""Source-grounded verification of a decoder proposal.

The 3.08M arm proposes a canonical command, but its proposal can lose or
invent an argument value. This module checks the proposal against the source
the person wrote:

1. If the source itself aligns to a canonical template, the command is
   reconstructed from that template with every value copied verbatim from the
   source. A canonical request is therefore returned exactly, and no model
   value can override the source.
2. Otherwise the proposal is kept, and only gate-failing slot values are
   re-picked as source spans by :func:`organ.hybrid.repair`.

Nothing here is prompt-specific: the templates are the caller's registry, and
every value is a slice of the source.
"""

from . import hybrid


def _reconstruct(segs, vals):
    out, vi = [], 0
    for kind, val in segs:
        if kind == "lit":
            out.append(val)
        else:
            out.append(vals[vi])
            vi += 1
    return "".join(out)


def verify(source, proposal="", templates=None):
    """Return (command, record) with the source-grounded canonical command.

    `record["mode"]` is ``verified`` when the source parsed as a canonical
    template, ``repaired`` when the proposal needed slot repairs, and
    ``proposal`` otherwise. `record["repairs"]` lists (old, new) value pairs.
    """
    source = (source or "").strip()
    templates = list(templates or ())
    if source and templates:
        aligned = hybrid.align(source, templates)
        if aligned is not None:
            segs, vals = aligned
            command = _reconstruct(segs, vals).strip()
            if command:
                template = "".join(
                    val if kind == "lit" else "{%s}" % val
                    for kind, val in segs)
                return command, {"mode": "verified", "repairs": [],
                                 "template": template, "values": list(vals)}
    if not proposal:
        return proposal, {"mode": "proposal", "repairs": []}
    fixed, repairs = hybrid.repair(source, proposal, templates)
    return fixed, {"mode": "repaired" if repairs else "proposal",
                   "repairs": repairs}
