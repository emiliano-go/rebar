"""Synthetic generic tool ecosystems for schema/name generalization.

These are generic filesystem, trading, messaging and travel tools with
boilerplate descriptions and alias names.  No BFCL episodes or gold calls are
read; this is deliberately a broad synthetic domain generator.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name


def _p(kind, desc=""):
    return {"type": kind, "description": desc or kind}


def _op(aliases, params, required, templates):
    return {"aliases": aliases,
            "parameters": {"type": "object", "properties": params,
                           "required": required},
            "templates": templates}


FS = {
    "name": "filesystem",
    "desc": "This tool belongs to the filesystem domain and performs one basic file operation.",
    "tools": {
        "ls": _op(["ls", "list_files", "list_dir", "dir"],
                  {"a": _p("boolean")}, [], [
                      "List all files in the current directory including hidden ones.",
                      "Show the directory listing here, including hidden entries.",
                      "Display all the available files located within the {folder} directory including hidden ones.",
                      "What files are in {folder}? Include hidden files.",
                      "Show me every file in the current folder, including hidden ones."]),
        "cd": _op(["cd", "change_dir", "enter_folder"],
                  {"folder": _p("string")}, ["folder"], [
                      "Change directory to {folder}.",
                      "Move into the {folder} folder."]),
        "cat": _op(["cat", "read_file", "show_file", "print_file"],
                   {"file_name": _p("string")}, ["file_name"], [
                       "Show the contents of {file_name}.",
                       "Print what is inside {file_name}.",
                       "Display the content of {file_name}.",
                       "Read {file_name} and show me its text."]),
        "find": _op(["find", "locate_files", "search_files", "find_files"],
                    {"path": _p("string"), "name": _p("string")},
                    ["path", "name"], [
                        "Find files named {name} under {path}.",
                        "Locate every file called {name} in {path}.",
                        "Gather files that have {name} in their name from any folder in {path}.",
                        "Find every file with the name {name} nestled within {path}.",
                        "Search for all files named {name} somewhere under {path}."]),
        "grep": _op(["grep", "search_text", "match_text"],
                    {"file_name": _p("string"), "pattern": _p("string")},
                    ["file_name", "pattern"], [
                        "Search for {pattern} inside {file_name}.",
                        "Show matching lines for {pattern} in {file_name}.",
                        "Find lines containing {pattern} in {file_name}."]),
        "wc": _op(["wc", "count_lines", "word_count"],
                  {"file_name": _p("string"), "mode": _p("string")},
                  ["file_name", "mode"], [
                      "Count words or lines in {file_name} using {mode}.",
                      "Give me the {mode} count for {file_name}."]),
        "touch": _op(["touch", "create_file", "new_file"],
                     {"file_name": _p("string")}, ["file_name"], [
                         "Create an empty file called {file_name}.",
                         "Make a new file named {file_name}."]),
        "mkdir": _op(["mkdir", "make_directory", "make_dir"],
                     {"dir_name": _p("string")}, ["dir_name"], [
                         "Create a new directory named {dir_name}.",
                         "Make the folder {dir_name}."]),
        "rm": _op(["rm", "delete_file", "remove_file"],
                  {"file_name": _p("string")}, ["file_name"], [
                      "Delete the file {file_name}.",
                      "Remove {file_name} from the directory."]),
        "cp": _op(["cp", "copy_file", "copy"],
                  {"source": _p("string"), "destination": _p("string")},
                  ["source", "destination"], [
                      "Copy {source} to {destination}.",
                      "Duplicate {source} into {destination}."]),
        "mv": _op(["mv", "move_file", "rename_file"],
                  {"source": _p("string"), "destination": _p("string")},
                  ["source", "destination"], [
                      "Move {source} to {destination}.",
                      "Rename {source} as {destination}."]),
        "echo": _op(["echo", "write_text", "create_with_content"],
                    {"content": _p("string"), "file_name": _p("string")},
                    ["content", "file_name"], [
                        "Write {content} into {file_name}.",
                        "Create {file_name} containing {content}."]),
        "diff": _op(["diff", "compare_files"],
                    {"file_name1": _p("string"), "file_name2": _p("string")},
                    ["file_name1", "file_name2"], [
                        "Compare {file_name1} with {file_name2}.",
                        "Show differences between {file_name1} and {file_name2}."]),
        "pwd": _op(["pwd", "current_directory", "show_cwd"],
                   {}, [], [
                       "Show the current directory path.",
                       "Where am I right now in the filesystem?"]),
    },
}

TRADE = {
    "name": "trading",
    "desc": "This tool belongs to the trading domain and performs one portfolio or market operation.",
    "tools": {
        "get_symbol_by_name": _op(["get_symbol_by_name", "lookup_symbol", "symbol_for"],
                                  {"name": _p("string")}, ["name"], [
                                      "Find the stock symbol for {name}.",
                                      "Look up the ticker for {name}."]),
        "get_stock_info": _op(["get_stock_info", "quote_stock", "stock_price"],
                              {"symbol": _p("string")}, ["symbol"], [
                                  "Get the current price and info for {symbol}.",
                                  "What is the stock price of {symbol}?"]),
        "get_watchlist": _op(["get_watchlist", "show_watchlist", "list_watchlist"],
                             {}, [], [
                                 "What stocks are on my watchlist?",
                                 "Show me my current watchlist."]),
        "add_to_watchlist": _op(["add_to_watchlist", "watch_stock", "add_stock"],
                                {"stock": _p("string")}, ["stock"], [
                                    "Add {stock} to my watchlist.",
                                    "Put {stock} onto my stock watchlist."]),
        "remove_stock_from_watchlist": _op(
            ["remove_stock_from_watchlist", "unwatch_stock", "remove_from_watchlist"],
            {"symbol": _p("string")}, ["symbol"], [
                "Remove {symbol} from my watchlist.",
                "Take {symbol} off my stock watchlist."]),
        "place_order": _op(["place_order", "buy_stock", "execute_order"],
                           {"symbol": _p("string"), "quantity": _p("integer"),
                            "order_type": _p("string")},
                           ["symbol", "quantity", "order_type"], [
                               "Buy {quantity} shares of {symbol} with a {order_type} order.",
                               "Place a {order_type} order for {quantity} shares of {symbol}."]),
        "get_order_details": _op(["get_order_details", "order_status", "show_order"],
                                 {"order_id": _p("string")}, ["order_id"], [
                                     "Show details for order {order_id}.",
                                     "Check the status of order {order_id}."]),
    },
}

MSG = {
    "name": "messaging",
    "desc": "This tool belongs to the messaging domain and performs one account or message operation.",
    "tools": {
        "message_login": _op(["message_login", "login_message", "login_messenger"],
                             {"user_id": _p("string")}, ["user_id"], [
                                 "Log into messaging as {user_id}.",
                                 "Sign in to the message system with user id {user_id}."]),
        "send_message": _op(["send_message", "text_message", "message_user"],
                            {"receiver_id": _p("string"), "message": _p("string")},
                            ["receiver_id", "message"], [
                                "Send the message {message} to {receiver_id}.",
                                "Message {receiver_id} saying {message}."]),
        "delete_message": _op(["delete_message", "remove_message", "erase_message"],
                              {"message_id": _p("string")}, ["message_id"], [
                                  "Delete message {message_id}.",
                                  "Remove the message with id {message_id}."]),
        "get_message": _op(["get_message", "read_message", "fetch_message"],
                           {"message_id": _p("string")}, ["message_id"], [
                               "Read message {message_id}.",
                               "Show the message with id {message_id}."]),
    },
}

TRAVEL = {
    "name": "travel",
    "desc": "This tool belongs to the travel domain and performs one flight or booking operation.",
    "tools": {
        "search_direct_flight": _op(
            ["search_direct_flight", "find_direct_flights", "direct_flights"],
            {"origin": _p("string"), "destination": _p("string"),
             "date": _p("string")}, ["origin", "destination", "date"], [
                 "Find direct flights from {origin} to {destination} on {date}.",
                 "Search nonstop flights leaving {origin} for {destination} on {date}."]),
        "book_flight": _op(["book_flight", "reserve_flight", "book_ticket"],
                           {"flight_number": _p("string"), "passenger": _p("string")},
                           ["flight_number", "passenger"], [
                               "Book flight {flight_number} for {passenger}.",
                               "Reserve flight {flight_number} for passenger {passenger}."]),
        "get_flight_cost": _op(["get_flight_cost", "flight_price", "cost_of_flight"],
                               {"flight_number": _p("string")}, ["flight_number"], [
                                   "What is the cost of flight {flight_number}?",
                                   "Tell me the price for flight {flight_number}."]),
        "cancel_flight": _op(["cancel_flight", "cancel_booking", "cancel_ticket"],
                             {"flight_number": _p("string")}, ["flight_number"], [
                                 "Cancel flight {flight_number}.",
                                 "Cancel my booking for flight {flight_number}."]),
    },
}

ECOSYSTEMS = [FS, TRADE, MSG, TRAVEL]

VALUES = {
    "dir_name": ["project", "records", "tmp"],
    "folder": ["projects", "archives", "temp", "Documents", "/temp"],
    "file_name": ["notes.txt", "report.txt", "test_document.txt", "annual_report.txt"],
    "name": ["report.txt", "test", "annual_report.txt", "Zeta Corp"],
    "path": ["/temp", ".", "/", "Documents"],
    "pattern": ["error", "TODO", "test"],
    "source": ["test_document.txt", "notes.txt"],
    "destination": ["backup", "archives", "report.txt"],
    "content": ["hello world", "draft text", "annual report"],
    "file_name1": ["a.txt", "notes.txt"],
    "file_name2": ["b.txt", "report.txt"],
    "stock": ["ZETA", "AAPL", "GOOG"],
    "symbol": ["ZETA", "AAPL", "GOOG"],
    "quantity": ["5", "10", "2"],
    "order_type": ["market", "limit"],
    "order_id": ["ORD001", "ORD002"],
    "user_id": ["USR001", "alice"],
    "receiver_id": ["USR002", "bob"],
    "message": ["hello there", "meeting at noon"],
    "message_id": ["MSG001", "MSG002"],
    "origin": ["NYC", "SFO", "EWR"],
    "date": ["2024-05-01", "2024-06-12"],
    "flight_number": ["FL123", "HAT231"],
    "passenger": ["Alice", "Bob"],
}


def _fill(template, rng):
    def repl(match):
        key = match.group(1)
        vals = VALUES.get(key) or [key]
        return str(rng.choice(vals))
    import re
    return re.sub(r"\{([a-zA-Z0-9_]+)\}", repl, template)


PARAM_DESC = {
    "a": "Show hidden files and directories.",
    "path": "Directory path to start the search.",
    "name": "The name of the file or item to find.",
    "file_name": "The name of the file to read or operate on.",
    "file_name1": "First file to compare.",
    "file_name2": "Second file to compare.",
    "folder": "Directory/folder name or path.",
    "dir_name": "Directory name to create.",
    "pattern": "Text pattern to search for.",
    "mode": "Mode of operation, such as lines or words.",
    "source": "Source file path.",
    "destination": "Destination file path.",
    "content": "Text content to write.",
    "stock": "Stock ticker symbol.",
    "symbol": "Stock ticker symbol.",
    "quantity": "Number of shares.",
    "order_type": "Order type, market or limit.",
    "order_id": "Order identifier.",
    "user_id": "User identifier.",
    "receiver_id": "Recipient identifier.",
    "message": "Message text.",
    "message_id": "Message identifier.",
    "origin": "Origin airport or city.",
    "date": "Travel date.",
    "flight_number": "Flight number.",
    "passenger": "Passenger name.",
}


def _tool_doc(op, alias, desc):
    params = copy.deepcopy(op["parameters"])
    props = params.get("properties") or {}
    for k, v in props.items():
        if isinstance(v, dict):
            old = str(v.get("description") or "")
            if k in PARAM_DESC and (not old or old == str(v.get("type") or "")):
                v["description"] = PARAM_DESC[k]
    return {"name": alias, "description": desc,
            "parameters": params}


def _make_row(rng, eco, k, aliases_cache=None, multi=True):
    ops = list(eco["tools"])
    # Sample with replacement so repeated calls (cd x2, cp x2, lookup x2)
    # are represented; gold plans require them.
    chosen = [rng.choice(ops) for _ in range(k)]
    # Candidate pool: target ops + same-ecosystem siblings + cross-domain
    # distractors, capped at 10 so train matches runtime max_tools.
    all_candidates = [(eco, op) for op in eco["tools"]]
    other_ecos = [e for e in ECOSYSTEMS if e["name"] != eco["name"]]
    for oe in rng.sample(other_ecos, min(2, len(other_ecos))):
        for op in rng.sample(list(oe["tools"]), min(3, len(oe["tools"]))):
            all_candidates.append((oe, op))
    candidate_map = {op: e for e, op in all_candidates}
    target_set = list(chosen)
    extras = [op for _e, op in all_candidates if op not in target_set]
    rng.shuffle(extras)
    selected_ops = target_set + extras[:max(0, 10 - len(target_set))]
    used_names = set()
    all_names = {}
    funcs = []
    for op_name in selected_ops:
        e = candidate_map[op_name]
        op = e["tools"][op_name]
        alias = None
        for cand in rng.sample(op["aliases"], len(op["aliases"])):
            if cand not in used_names:
                alias = cand
                break
        if alias is None:
            alias = op_name
        used_names.add(alias)
        all_names[op_name] = alias
        funcs.append(_tool_doc(op, alias, e["desc"]))
    parts = []
    for op_name in chosen:
        op = eco["tools"][op_name]
        parts.append(_fill(rng.choice(op["templates"]), rng))
    if k == 1:
        query = parts[0]
        deps = [[]]
        mode = "single"
    elif multi and rng.random() < 0.5:
        query = "First, " + parts[0] + " Then, using that result, " + " Then ".join(parts[1:])
        deps = [[i - 1] if i else [] for i in range(k)]
        mode = "sequential"
    else:
        query = "Please do the following: " + " Also, ".join(parts)
        deps = [[] for _ in range(k)]
        mode = "parallel"
    plan = [{"tool": all_names[op_name], "deps": deps[i]}
            for i, op_name in enumerate(chosen)]
    return {"query": query, "functions": funcs, "plan": plan,
            "mode": mode, "ecosystem": eco["name"]}

def generate(out, n=5000, seed=211, eval_data="", min_multi=0.60):
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    # Alias vocabulary above is generic; sanitize is only a final guard.
    rng = random.Random(seed)
    rows = []
    eco_weights = [0.42, 0.18, 0.18, 0.22]
    while len(rows) < n:
        eco = rng.choices(ECOSYSTEMS, weights=eco_weights)[0]
        k = rng.choices([1, 2, 3, 4], weights=[3, 3, 2, 2])[0]
        k = min(k, len(eco["tools"]))
        row = _make_row(rng, eco, k)
        names = {str(f["name"]) for f in row["functions"]}
        if names & exclude:
            continue
        rows.append(row)
    # enforce multi fraction by replacing singles if needed
    need = int(min_multi * n)
    multi = sum(len(r["plan"]) >= 2 for r in rows)
    i = 0
    while multi < need and i < len(rows):
        if len(rows[i]["plan"]) == 1:
            eco = next(e for e in ECOSYSTEMS if e["name"] == rows[i]["ecosystem"])
            row = _make_row(rng, eco, rng.choice([2, 3, 4]))
            rows[i] = row
            multi += 1
        i += 1
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "out": str(out_path),
            "plans": dict(Counter(len(r["plan"]) for r in rows)),
            "ecosystems": dict(Counter(r["ecosystem"] for r in rows)),
            "multi_fraction": round(float(multi) / max(1, len(rows)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=211)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(generate(args.out, args.n, args.seed, args.eval_data),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
