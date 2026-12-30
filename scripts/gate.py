#!/usr/bin/env python3
"""The gate: type rows into a clean engine and judge each by code, not by a model.

    python3 scripts/gate.py --key KEY.json --env ENGINE.env --work DIR [--rows showcase.md] [--port 8899]

A row passes when the stores changed exactly as the key says, the reply holds what the key
asks for and none of what it forbids, a row that wants an answer was not declined, and no
internals leaked. The key and the rows are private files, never part of this repository.
Dates in a key are relative to the run date: {d0} {d1} {d-1} {next:tue} {dom:3} {past:20}
{md:01-14} {until:01-14} (days) {age:2019} (years).
"""
import argparse
import base64
import collections
import datetime as dt
import json
import re
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TODAY = dt.date.today()
MONTHS = "january february march april may june july august september october november december".split()
DAYS = "mon tue wed thu fri sat sun".split()
MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"


def token(m):
    name, _, arg = m[1].partition(":")
    if name.startswith("d") and name != "dom":
        return str(TODAY + dt.timedelta(int(name[1:])))
    if name == "next":
        return str(TODAY + dt.timedelta((DAYS.index(arg) - TODAY.weekday() - 1) % 7 + 1))
    if name in ("dom", "past"):
        step = 1 if name == "dom" else -1
        day = TODAY + dt.timedelta(step)
        while day.day != int(arg):
            day += dt.timedelta(step)
        return str(day)
    if name in ("md", "until"):
        month, day = map(int, arg.split("-"))
        when = dt.date(TODAY.year, month, day)
        when = when if when >= TODAY else when.replace(year=TODAY.year + 1)
        return str(when) if name == "md" else str((when - TODAY).days)
    if name == "age":
        return str(TODAY.year - int(arg))
    raise ValueError("unknown token " + m[1])


def fill(text):
    return re.sub(r"\{([a-z]+-?\d*(?::[\w-]+)?)\}", token, text)


def iso(month, day, year):
    month = [n[:3] for n in MONTHS].index(month[:3]) + 1
    years = [int(year)] if year else [TODAY.year - 1, TODAY.year, TODAY.year + 1]
    try:
        return str(min((dt.date(y, month, int(day)) for y in years), key=lambda d: abs((d - TODAY).days)))
    except ValueError:
        return "%s %s" % (day, month)


def normal(text):
    """Lower case, one spelling for dates and for amounts."""
    s = text.lower().replace("*", "").replace("’", "'")
    s = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + MONTH + r"\b(?:,?\s+(20\d\d))?", lambda m: iso(m[2], m[1], m[3]), s)
    s = re.sub(r"\b" + MONTH + r"\s+(\d{1,2})\b(?!\.\d)(?:,?\s+(20\d\d))?", lambda m: iso(m[1], m[2], m[3]), s)
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    return re.sub(r"(\d+)\.(\d*?)0+(?!\d)", lambda m: m[1] + ("." + m[2] if m[2] else ""), s)


def holds(said, wanted):
    wanted = normal(fill(wanted))
    if re.fullmatch(r"-?\d+(\.\d+)?", wanted):      # "11" is also said by "11:00"
        return re.search(r"(?<![\d.:-])" + re.escape(wanted) + r"(?::00(?::00)?(?!\d)|(?![\d:-]|\.\d))", said) is not None
    if wanted in MONTHS:        # `normal` has written the dates of the reply as numbers
        return wanted in said or re.search(r"\b\d{4}-%02d-\d\d" % (MONTHS.index(wanted) + 1), said) is not None
    return wanted in said


def refusals():
    found = []

    def walk(node, key=""):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif key.startswith(("refusal.", "web.none", "web.unreachable")) and not key.endswith(("_next", "_can")):
            for line in node if isinstance(node, list) else [node]:
                head = normal(str(line).split("{")[0]).strip()
                if len(head) >= 12:
                    found.append(head[:28])
    walk(json.loads((ROOT / "core_py/locales/en.json").read_text()))
    return found + ["i could not get an answer", "who do you mean", "before i go on", "i think this is about",
                    "i found nothing", "nothing matches", "nothing in ", "i couldn't", "i don't have"]


REFUSALS = refusals()
LEAKS = re.compile(r'^\s*\{"|owner: default|tenant: user|space: personal|valid_from|effect=write|\[record:')
CONFIRMS = re.compile(r"yes or no|say yes|confirm|shall i")


def stores(folder):
    """{store: {id: record}} from each user's database; the .json files beside it are not current."""
    out = {}
    for path in Path(folder).glob("users/*/rebar.db"):
        db = sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=10)
        try:
            for name, payload in db.execute("select tool, payload from archives"):
                out[name] = {str(r.get("id", i)): r for i, r in enumerate(json.loads(payload))}
        finally:
            db.close()
    return out


def changes(before, after):
    out = []
    for name in sorted(set(before) | set(after)):
        a, b = before.get(name, {}), after.get(name, {})
        out += [("+", name, b[k]) for k in b if k not in a]
        out += [("-", name, a[k]) for k in a if k not in b]
        out += [("~", name, b[k]) for k in b if k in a and a[k] != b[k]]
    return out


def writes_match(spec, got):
    """`spec`: [[sign, "store|store", [values]]]. Every expected change once, and no other."""
    left = list(got)
    for sign, names, values in spec:
        for change in left:
            record = normal(json.dumps(change[2], ensure_ascii=False))
            if change[0] == sign and change[1] in names.split("|") and all(holds(record, v) for v in values):
                left.remove(change)
                break
        else:
            return "missing %s %s %s" % (sign, names, values)
    return "unexpected %s %s" % (left[0][0], left[0][1]) if left else ""


def judge(row, reply, got):
    said = normal(reply)
    declined = any(said.lstrip("“\"' ").startswith(r) for r in REFUSALS)
    kind = row.get("k", "")
    if reply.startswith("ERROR"):
        return "error"
    if LEAKS.search(said):
        return "internals in the reply"
    bad = writes_match(row.get("w", []), got)
    if bad:
        return "write: " + bad
    for group in row.get("a", []):
        if not any(holds(said, one) for one in group.split("|")):
            if not (kind == "no" and declined):
                return "reply lacks " + group
    for one in row.get("not", []):
        if holds(said, one):
            return "reply holds " + one
    if kind == "confirm" and not CONFIRMS.search(said):
        return "did not ask to confirm"
    if kind == "ask" and not (declined or "?" in said):
        return "did not ask"
    if kind == "no" and not (declined or row.get("a")):
        return "did not decline"
    if kind == "" and declined:
        return "declined"
    return ""


def showcase_rows(path):
    section, rows = "", {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("## "):
            section = line[3:]
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0].isdigit():
            rows[int(cells[0])] = (section, cells[1])
    return rows


def content(typed, base):
    found = re.match(r"\[(?:attach|adjunta) (images/[^\]]+)\]\s*(.*)", typed)
    if not found:
        return typed
    data = base64.b64encode((base / found[1]).read_bytes()).decode()
    kind = "png" if found[1].endswith("png") else "jpeg"
    return [{"type": "text", "text": found[2]},
            {"type": "image_url", "image_url": {"url": "data:image/%s;base64,%s" % (kind, data)}}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rows")
    ap.add_argument("--images", default=str(Path.home() / "Documents/rebar-concrete-showcase"))
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--name", default="run")
    a = ap.parse_args()
    work = Path(a.work)
    data = work / a.name / "data"
    subprocess.run(["rm", "-rf", str(work / a.name)], check=True)
    (data / "users/default").mkdir(parents=True)
    (data / "users/default/settings.json").write_text('{"auto_web": true}')
    typed = showcase_rows(a.rows) if a.rows else {}
    rows = json.loads(Path(a.key).read_text())
    env = work / a.name / "engine.env"
    keep = [l for l in Path(a.env).read_text().splitlines()
            if not l.startswith(("REBAR_TOOL_DATA=", "REBAR_API_PORT=", "REBAR_OBSERVE_DIR=", "REBAR_WEB_CACHE_DIR=",
                                 "REBAR_ORGAN_RS_ARCHIVE="))]
    env.write_text("\n".join(keep + ["REBAR_TOOL_DATA=%s" % data, "REBAR_ORGAN_RS_ARCHIVE=%s" % (work / a.name / "organ"),
                                     "REBAR_API_PORT=%d" % a.port,
                                     "REBAR_OBSERVE_DIR=%s" % (work / a.name / "trace"),
                                     "REBAR_WEB_CACHE_DIR=%s" % (work / "web-cache")]) + "\n")
    env.chmod(0o600)
    unit, log = "rebar-gate-engine", work / a.name / "engine.log"
    subprocess.run(["systemd-run", "--user", "-q", "--collect", "--unit=" + unit, "-p", "WorkingDirectory=%s" % ROOT,
                    "-p", "EnvironmentFile=%s" % env, "-p", "MemoryMax=4G", "-p", "StandardOutput=truncate:%s" % log,
                    "-p", "StandardError=truncate:%s" % log, str(ROOT / ".venv/bin/python"), "-u",
                    "tool_system/rebar_api.py"], check=True)
    url = "http://127.0.0.1:%d/v1/" % a.port
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(url + "models", timeout=2)
                break
            except OSError:
                time.sleep(2)
        history, section, verdicts = [], None, []
        with open(work / (a.name + ".jsonl"), "w") as out:
            for row in rows:
                part, q = typed.get(row.get("n"), (row.get("section", ""), row.get("q")))
                if part != section:
                    section, history = part, []
                history.append({"role": "user", "content": content(q, Path(a.images))})
                req = urllib.request.Request(url + "chat/completions", json.dumps(
                    {"model": "rebar", "messages": history}).encode(), {"Content-Type": "application/json"})
                before, t = stores(data), time.time()
                try:
                    reply = json.load(urllib.request.urlopen(req, timeout=240))["choices"][0]["message"]["content"] or ""
                except Exception as e:  # recorded as the row's outcome, never retried
                    reply = "ERROR %r" % e
                got = changes(before, stores(data))
                history.append({"role": "assistant", "content": reply})
                why = judge(row, reply, got)
                verdicts.append((section, why))
                if len(verdicts) == 5 and all(w == "error" for _, w in verdicts):
                    raise SystemExit("every row errors: the engine is broken, see %s" % log)
                out.write(json.dumps({"n": row.get("n"), "section": section, "q": q, "pass": not why, "why": why,
                                      "said": reply, "changes": got, "s": round(time.time() - t, 1)}) + "\n")
                out.flush()
    finally:
        subprocess.run(["systemctl", "--user", "stop", unit], check=False)
    by = collections.defaultdict(lambda: [0, 0])
    for section, why in verdicts:
        by[section.split(" (")[0]][0] += not why
        by[section.split(" (")[0]][1] += 1
    for section, (ok, n) in by.items():
        print("%-48s %3d / %d" % (section, ok, n))
    print("TOTAL %d / %d" % (sum(v[0] for v in by.values()), sum(v[1] for v in by.values())))


if __name__ == "__main__":
    main()
