"""Context-dependent sales queries resolved through the facts graph.

"Give me the sales of Solar's provider" needs two reads no single-step
path makes: Solar's provider is Solaris LTD (a taught relation), and
Solaris LTD's sales are its invoice records. _multihop_answer walks
the facts store (alias edges from plain titles, relation edges from
possessive titles), expanding aliases when a direct edge is missing,
then sums invoices for the resolved entity - with every hop cited in
`rationale`. Missing, ambiguous, or cyclic links abstain naming the
step that stopped. Gates here pin each of those behaviours plus the
ordinary-turn regression.
"""
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: F401  before the engine puts model/ on sys.path
from core_py import sqlite_store

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-52s %s %s" % (name, "ok" if ok else "FAIL",
                          "" if ok else str(detail)[:120]), flush=True)


def fresh(invoices=()):
    import paraphrase_battery as PB
    from rebartools.tool_ctl import ToolCtl
    root = "/tmp/rebar_multihop_item"
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in PB.SEED.items():
        sqlite_store.save_records(user, fn[:-len(".json")], recs)
    sqlite_store.save_records(user, "invoices", list(invoices))
    os.makedirs(os.path.join(user, "documents", "inbox"), exist_ok=True)
    for _ in range(20):
        try:
            return root, ToolCtl(user="default", data=root)
        except ValueError as e:
            missing = re.findall(r"archive file '([^']+)'", str(e))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    json.dump([], open(p, "w"))
    raise RuntimeError("registry still invalid after seeding")


def inv(i, title, amount):
    return {"id": "i%d" % i, "title": title, "amount": amount,
            "due": "2026-12-20", "done": True}


def ask(ctl, text):
    r = ctl.handle(text)
    if r.get("status") == "pending_confirm":
        r = ctl.handle("confirm")
    return r


def sales_of(r):
    recs = r.get("records") or []
    return recs[0].get("sales") if recs else None


def main():
    solar_inv = [inv(1, "Solaris LTD invoice A", 100),
                 inv(2, "Solaris LTD invoice B", 250),
                 inv(3, "OtherCorp invoice", 999)]

    # 1. alias: "Solar" is Solaris LTD
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Solar is Solaris LTD")
    r = ask(ctl, "what are the sales of Solar")
    gate("alias sales summed", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("alias rationale cites record", any(
        "Solar is Solaris LTD" in s for s in r.get("rationale") or []), r)

    # 2. one relation hop: Solar's provider
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Solar's provider is Solaris LTD")
    r = ask(ctl, "Give me the sales of Solar's provider")
    gate("provider sales summed", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("provider rationale cites hop", any(
        "provider" in s for s in r.get("rationale") or []), r)

    # 3. two hops: provider's parent
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70)])
    ctl.handle("remember that Solar's provider is Solaris LTD")
    ctl.handle("remember that Solaris LTD's parent is Helios Group")
    r = ask(ctl, "sales of Solar's provider's parent")
    gate("two-hop parent sales", r.get("status") == "done"
         and sales_of(r) == 70, r)
    gate("two-hop rationale has both hops",
         len(r.get("rationale") or []) >= 3, r)

    # 4. alias expansion then relation
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70)])
    ctl.handle("remember that Solar is Solaris LTD")
    ctl.handle("remember that Solaris LTD's provider is Helios Group")
    r = ask(ctl, "sales of Solar's provider")
    gate("alias-then-relation sales", r.get("status") == "done"
         and sales_of(r) == 70, r)

    # 5. missing link abstains, names the stop, writes nothing
    root, ctl = fresh(solar_inv)
    r = ask(ctl, "sales of Lunar's provider")
    gate("missing link abstains", r.get("status") == "abstain"
         and sales_of(r) is None, r)
    shop = json.load(open(os.path.join(root, "users", "default",
                                       "invoices.json")))
    gate("missing link wrote nothing", len(shop) == 3, shop)

    # 6. ambiguous relation abstains (seeded directly: teaching the
    # same title twice updates one record, duplicates only arise from
    # hand-edited or imported stores - which is when ambiguity bites)
    root, ctl = fresh(solar_inv)
    fpath = os.path.join(root, "users", "default", "facts.json")
    json.dump([
        {"id": "f1", "title": "solar's provider", "value": "Solaris LTD"},
        {"id": "f2", "title": "solar's provider", "value": "OtherCorp"},
    ], open(fpath, "w"))
    r = ask(ctl, "sales of Solar's provider")
    gate("ambiguous provider abstains", r.get("status") == "abstain"
         and "ambiguous" in str(r.get("note", "")), r)
    gate("ambiguous provider warns with sources",
         r.get("warnings") and r["warnings"][0]["kind"] == "conflict"
         and set(r["warnings"][0]["values"])
         == {"Solaris LTD", "OtherCorp"}
         and len(r["warnings"][0]["sources"]) == 2, r)
    gate("ambiguous provider offers choices", any(
        a.get("text") == "sales of Solaris LTD"
        for a in r.get("actions") or [])
         and any(a.get("text") == "sales of OtherCorp"
                 for a in r.get("actions") or []), r)
    gate("conflict answer shows mismatch section",
         "Warning: your records mismatch:" in str(r.get("answer") or "")
         and "Solaris LTD" in str(r.get("answer") or "")
         and "OtherCorp" in str(r.get("answer") or ""), r)

    # 7. cycle abstains
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Alpha's provider is Beta")
    ctl.handle("remember that Beta's provider is Alpha")
    r = ask(ctl, "sales of Alpha's provider's provider's provider")
    gate("cycle abstains", r.get("status") == "abstain"
         and "cycles" in str(r.get("note", "")), r)

    # 8. resolved entity with no invoices: honest zero
    _, ctl = fresh([])
    ctl.handle("remember that Solar is Solaris LTD")
    r = ask(ctl, "what are the sales of Solar")
    gate("no invoices -> done zero", r.get("status") == "done"
         and sales_of(r) == 0, r)

    # 9. direct entity, no chain needed
    _, ctl = fresh(solar_inv)
    r = ask(ctl, "what are the sales of Solaris LTD")
    gate("direct entity sales", r.get("status") == "done"
         and sales_of(r) == 350, r)

    # 9b. three hops: provider -> parent -> owner
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70),
                                inv(5, "Apollo Holdings invoice", 55)])
    ctl.handle("remember that Solar's provider is Solaris LTD")
    ctl.handle("remember that Solaris LTD's parent is Helios Group")
    ctl.handle("remember that Helios Group's owner is Apollo Holdings")
    r = ask(ctl, "sales of Solar's provider's parent's owner")
    gate("three-hop owner sales", r.get("status") == "done"
         and sales_of(r) == 55, r)

    # 9c. relation synonym: taught "vendor", asked "provider"
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Solar's vendor is Solaris LTD")
    r = ask(ctl, "sales of Solar's provider")
    gate("vendor/provider synonym", r.get("status") == "done"
         and sales_of(r) == 350, r)

    # 9d. untaught similarity inference: Solar ~ Solaris LTD from the
    # invoice titles alone, rationale labelled as inference
    _, ctl = fresh(solar_inv)
    r = ask(ctl, "what are the sales of Solar")
    gate("untaught alias inferred sales", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("untaught alias rationale says inferred", any(
        "inferred" in s and "Solaris LTD" in s
        for s in r.get("rationale") or []), r)
    gate("answer is a latex sentence",
         isinstance(r.get("answer"), str) and "$" in r["answer"]
         and "Solaris LTD" in r["answer"] and "350" in r["answer"], r)
    gate("persist-alias action offered", any(
        a.get("action") == "persist_alias"
        and a.get("from") == "Solar" and a.get("to") == "Solaris LTD"
        for a in r.get("actions") or []), r)

    # 9e. untaught alias + taught relation chain
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70)])
    ctl.handle("remember that Solaris LTD's provider is Helios Group")
    r = ask(ctl, "sales of Solar's provider")
    gate("untaught alias + taught relation", r.get("status") == "done"
         and sales_of(r) == 70, r)

    # 9f. ambiguous similarity abstains (SolarEast also matches "Solar")
    _, ctl = fresh(solar_inv + [inv(6, "SolarEast invoice", 10)])
    r = ask(ctl, "sales of Solar")
    gate("ambiguous similarity abstains", r.get("status") == "abstain"
         and "ambiguous" in str(r.get("note", "")), r)
    gate("ambiguous similarity offers choices", any(
        a.get("action") == "resolve_choice"
        and a.get("text") == "sales of Solaris LTD"
        for a in r.get("actions") or [])
         and any(a.get("text") == "sales of SolarEast"
                 for a in r.get("actions") or [])
         and "Which did you mean" in str(r.get("answer") or ""), r)

    # 9g. spreadsheets: provider edge + sales sum from ingested CSVs,
    # untaught alias inferred from the sheet's own entity names
    root, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "providers.csv"), "w").write(
        "company,provider\nSolaris LTD,Helios Group\nOtherCorp,Shell\n")
    open(os.path.join(inbox, "sales.csv"), "w").write(
        "company,revenue\nHelios Group,70\nSolaris LTD,350\n")
    r = ask(ctl, "Give me the sales of Solar's provider")
    gate("spreadsheet provider sales", r.get("status") == "done"
         and sales_of(r) == 70, r)
    gate("spreadsheet rationale cites files", any(
        "providers.csv" in s for s in r.get("rationale") or [])
         and any("sales.csv" in s for s in r.get("rationale") or []), r)
    r = ask(ctl, "what are the sales of Solar")
    gate("spreadsheet direct sales inferred", r.get("status") == "done"
         and sales_of(r) == 350
         and any("inferred" in s for s in r.get("rationale") or []), r)

    # 9h. combined sources: invoices.json + sales.csv sum together,
    # each cited separately
    root, ctl = fresh([inv(1, "Helios Group invoice", 100)])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "providers.csv"), "w").write(
        "company,provider\nSolaris LTD,Helios Group\n")
    open(os.path.join(inbox, "sales.csv"), "w").write(
        "company,revenue\nHelios Group,250\n")
    r = ask(ctl, "sales of Solar's provider")
    gate("combined sources sum", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("combined rationale cites both", any(
        "sales.csv" in s for s in r.get("rationale") or [])
         and any("invoices for" in s for s in r.get("rationale") or []), r)

    # 9h2. duplicate export across sources counts once; same title at
    # a different amount warns and keeps the invoice figure
    root, ctl = fresh([inv(1, "Helios Group invoice", 70)])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "export.csv"), "w").write(
        "name,amount\nHelios Group invoice,70\n")
    r = ask(ctl, "what are the sales of Helios Group")
    gate("duplicate export counted once", r.get("status") == "done"
         and sales_of(r) == 70, r)
    open(os.path.join(inbox, "export.csv"), "w").write(
        "name,amount\nHelios Group invoice,71\n")
    r = ask(ctl, "what are the sales of Helios Group")
    gate("amount mismatch warns, invoice wins",
         r.get("status") == "done" and sales_of(r) == 70
         and r.get("warnings")
         and r["warnings"][0]["kind"] == "duplicate-amount"
         and r["warnings"][0]["values"] == [70, 71]
         and "export.csv" in r["warnings"][0]["sources"], r)
    gate("mismatch answer shows warning section",
         "Warning: your records mismatch:" in str(r.get("answer") or "")
         and "invoices.json" in str(r.get("answer") or "")
         and "export.csv" in str(r.get("answer") or "")
         and "70" in str(r.get("answer") or "")
         and "71" in str(r.get("answer") or ""), r)

    # 9h3. stale + unreadable source warnings ride along on a done
    # answer (old.csv 200 days older than new.csv; broken.json invalid)
    import time as _time
    root, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    _old = os.path.join(inbox, "old_sales.csv")
    open(_old, "w").write("company,revenue\nHelios Group,70\n")
    _past = _time.time() - 200 * 86400
    os.utime(_old, (_past, _past))
    open(os.path.join(inbox, "new_sales.csv"), "w").write(
        "company,revenue\nHelios Group,30\n")
    open(os.path.join(inbox, "broken.json"), "w").write("{not json")
    r = ask(ctl, "what are the sales of Helios Group")
    gate("stale source warned", r.get("status") == "done"
         and sales_of(r) == 100
         and any(w["kind"] == "stale" and "old_sales.csv" in w["sources"]
                 for w in r.get("warnings") or []), r)
    gate("unreadable source warned", any(
        w["kind"] == "unreadable" and "broken.json" in w["sources"]
        for w in r.get("warnings") or []), r)

    # 9i. prose text source: relation + priced lines in a .txt note
    _, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    open(os.path.join(inbox, "notes.txt"), "w").write(
        "Solaris LTD's provider is Helios Group\n"
        "Helios Group sales was 70\n")
    r = ask(ctl, "sales of Solar's provider")
    gate("txt provider+sales", r.get("status") == "done"
         and sales_of(r) == 70
         and any("notes.txt" in s for s in r.get("rationale") or []), r)

    # 9j. markdown table source
    _, ctl = fresh([])
    open(os.path.join(inbox, "providers.md"), "w").write(
        "| company | provider |\n|---|---|\n"
        "| Solaris LTD | Helios Group |\n")
    open(os.path.join(inbox, "sales.md"), "w").write(
        "| company | revenue |\n|---|---|\n| Helios Group | 70 |\n")
    r = ask(ctl, "sales of Solar's provider")
    gate("markdown provider+sales", r.get("status") == "done"
         and sales_of(r) == 70
         and any("providers.md" in s for s in r.get("rationale") or []), r)

    # 9k. sqlite source: providers + sales tables in one database file
    import sqlite3
    _, ctl = fresh([])
    dbp = os.path.join(inbox, "ops.db")
    conn = sqlite3.connect(dbp)
    conn.execute("CREATE TABLE providers (company TEXT, provider TEXT)")
    conn.execute("INSERT INTO providers VALUES ('Solaris LTD',"
                 " 'Helios Group')")
    conn.execute("CREATE TABLE sales (company TEXT, revenue REAL)")
    conn.execute("INSERT INTO sales VALUES ('Helios Group', 70)")
    conn.commit()
    conn.close()
    r = ask(ctl, "sales of Solar's provider")
    gate("sqlite provider+sales", r.get("status") == "done"
         and sales_of(r) == 70
         and any("ops.db" in s for s in r.get("rationale") or []), r)

    # 9l. pdf source (skipped cleanly where pdftotext is absent)
    if shutil.which("pdftotext"):
        _, ctl = fresh([])
        pdf_lines = ["Solaris LTD's provider is Helios Group",
                     "Helios Group sales was 70"]
        stream = "BT /F1 12 Tf 50 750 Td"
        for ln in pdf_lines:
            stream += " (%s) Tj 0 -20 Td" % ln.replace("(", "\\(") \
                .replace(")", "\\)")
        stream += " ET"
        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n%s\nendstream"
            % (len(stream), stream.encode()),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        pdf = b"%PDF-1.4\n"
        offsets = []
        for i, body in enumerate(objs, 1):
            offsets.append(len(pdf))
            pdf += b"%d 0 obj\n%s\nendobj\n" % (i, body)
        xref = len(pdf)
        pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
        for off in offsets:
            pdf += b"%010d 00000 n \n" % off
        pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" \
            % (len(objs) + 1, xref)
        open(os.path.join(inbox, "providers.pdf"), "wb").write(pdf)
        r = ask(ctl, "sales of Solar's provider")
        gate("pdf provider+sales", r.get("status") == "done"
             and sales_of(r) == 70
             and any("providers.pdf" in s
                     for s in r.get("rationale") or []), r)

    # 9m. harness-connected database outside the documents tree:
    # connect() registers it in the manifest; the resolver finds the
    # provider edge and sales there, cited by db#table
    import sqlite3 as _sq
    root, ctl = fresh([])
    _ext = os.path.join(root, "external_ops.db")
    _conn = _sq.connect(_ext)
    _conn.execute("CREATE TABLE providers (company TEXT, provider TEXT)")
    _conn.execute("INSERT INTO providers VALUES ('Solaris LTD',"
                  " 'Helios Group')")
    _conn.execute("CREATE TABLE sales (company TEXT, revenue REAL,"
                  " date TEXT)")
    _conn.execute("INSERT INTO sales VALUES ('Helios Group', 70,"
                  " '2026-12-01')")
    _conn.commit(); _conn.close()
    _name, _err = ctl.databases.connect(_ext, "ops")
    gate("external db connects", _err is None, _err)
    r = ask(ctl, "Give me the sales of Solar's provider")
    gate("connected-db provider sales", r.get("status") == "done"
         and sales_of(r) == 70
         and any("ops#" in s for s in r.get("rationale") or []), r)
    # parity: the resolver's sum and DatabaseLayer.ask's SUM over the
    # same connected table must agree (two engines, one number)
    _r2 = ask(ctl, "what are the sales of Helios Group")
    _ra = ctl.databases.ask("total revenue")
    _ev = (_ra.get("evidence") or [{}])[0].get("value")
    gate("resolver/ask parity", sales_of(_r2) == 70 and _ev == 70,
         (_r2, _ra))

    # 9n. DB-API connection injected by the harness (no file path):
    # multisource reads rows off any cursor() connection
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "tools"))
    import multisource as _ms
    class _Cur:
        description = None
        def execute(self, q):
            if "sqlite_master" in q:
                self._rows = [("providers",), ("sales",)]
            elif "providers" in q:
                self._rows = [("Solaris LTD", "Helios Group")]
                self.description = [("company",), ("provider",)]
            else:
                self._rows = [("Helios Group", 70)]
                self.description = [("company",), ("revenue",)]
        def fetchall(self):
            return self._rows
    class _Conn:
        def cursor(self):
            return _Cur()
    _e, _s, _n = _ms.scan("/tmp/rebar_multihop_nodata",
                          databases=[{"name": "fake",
                                      "connection": _Conn()}])
    gate("db-api connection edges", any(
        e[0] == "Solaris LTD" and e[2] == "Helios Group" for e in _e), _e)
    gate("db-api connection sales", any(
        x["amount"] == 70.0 for x in _s), _s)

    # 9o. wrapped prose: relation + priced sentences split across
    # lines inside a paragraph resolve after paragraph reconstruction
    _, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "prose.txt"), "w").write(
        "Helios Group is a large conglomerate. Solaris LTD's provider is\n"
        "Helios Group, according to the registry filing. Helios Group "
        "sales\nwere 70 last year.\n")
    r = ask(ctl, "sales of Solar's provider")
    gate("wrapped prose provider+sales", r.get("status") == "done"
         and sales_of(r) == 70
         and any("prose.txt" in s for s in r.get("rationale") or []), r)

    # 9p. identity dedupe by document ref (no shared title), and a
    # ref match at a different amount warns and keeps the invoice
    root, ctl = fresh([{"id": "INV-1", "title": "Helios Group invoice",
                        "amount": 70, "due": "2026-12-01", "done": True}])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "export2.csv"), "w").write(
        "ref,company,amount,date\nINV-1,Helios Group,70,2026-12-01\n")
    r = ask(ctl, "what are the sales of Helios Group")
    gate("ref duplicate counted once", r.get("status") == "done"
         and sales_of(r) == 70, r)
    open(os.path.join(inbox, "export2.csv"), "w").write(
        "ref,company,amount,date\nINV-1,Helios Group,71,2026-12-01\n")
    r = ask(ctl, "what are the sales of Helios Group")
    gate("ref mismatch warns, invoice wins", sales_of(r) == 70
         and any(w["kind"] == "duplicate-amount"
                 and w["values"] == [70, 71]
                 for w in r.get("warnings") or []), r)

    # 9q. timeout warning: fake clock jumps past the deadline after
    # the first file (deterministic; scan keeps the first file's rows)
    _, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "a_sales.csv"), "w").write(
        "company,revenue\nHelios Group,70\n")
    open(os.path.join(inbox, "b_sales.csv"), "w").write(
        "company,revenue\nHelios Group,30\n")
    _ticks = iter([0.0, 0.0, 9999.0, 9999.0, 9999.0])
    _orig_now = _ms._now
    _ms._now = lambda: next(_ticks, 9999.0)
    _mods = [_ms]
    try:
        import tools.multisource as _msp
        _mods.append(_msp)
        _msp._now = _ms._now
    except Exception:
        pass
    try:
        r = ask(ctl, "what are the sales of Helios Group")
    finally:
        for _m in _mods:
            _m._now = _orig_now
    gate("timeout warns partial scan", r.get("status") == "done"
         and any(w["kind"] == "timeout"
                 for w in r.get("warnings") or []), r)

    # 10. ordinary turn unaffected
    _, ctl = fresh(solar_inv)
    r = ask(ctl, "what is on my shopping list")
    gate("ordinary turn unaffected", r.get("status") == "done"
         and r.get("tool") == "shopping", r)

    print("multihop_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"),
          flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
