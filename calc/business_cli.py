"""Command line entry point for asking a table a money question."""
import business_vocab  # noqa: F401  (bootstrap: path/import setup)
from business_parse import load, read, resolve
from business_answer import answer, text
import argparse



def main(argv=None):
    ap = argparse.ArgumentParser(
        description="a money question over one csv or a directory of them")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--table")
    where.add_argument("--dir")
    ap.add_argument("--ask")
    ap.add_argument("--list", action="store_true",
                    help="show the tables in --dir and what each can answer")
    a = ap.parse_args(argv)
    if a.dir:
        import sources
        entries = sources.scan(a.dir)
        if a.list:
            print(sources.text(entries))
            return 0 if entries else 1
        if not a.ask:
            ap.error("--dir needs --ask or --list")
        query, refusal = read(a.ask)
        if query is None:
            print(text(refusal or {}))
            return 1
        entry, refusal = sources.choose(entries, query)
        if entry is None:
            print(text(refusal or {}))
            return 1
        try:
            table = load(entry["path"])
        except ValueError as exc:
            print(text({"asked": a.ask, "why": str(exc)}))
            return 1
        query["asked"] = a.ask
        fixed, why = resolve(query, table)
        if why:
            print(text({"asked": a.ask, "why": why}))
            return 1
        print(text(answer(table, fixed)))
        return 0
    if not a.ask:
        ap.error("--table needs --ask")
    try:
        table = load(a.table)
    except ValueError as exc:
        print(text({"asked": a.ask, "why": str(exc)}))
        return 1
    query, refusal = read(a.ask)
    if query is None:
        print(text(refusal or {}))
        return 1
    query["asked"] = a.ask
    fixed, why = resolve(query, table)
    if why:
        print(text({"asked": a.ask, "why": why}))
        return 1
    print(text(answer(table, fixed)))
    return 0
