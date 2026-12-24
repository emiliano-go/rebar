"""Build a labeled corpus of real Rebar screenshots for the image organ.

Every image is a real render of a real Rebar turn: the engine runs the
query against an isolated data root, the response dict is rendered as a
product chat window, and chromium screenshots it. Labels come from the call
that was made (class = canonical template, values = the arguments typed),
not from a model's guess about the image.

The isolated data root is created under the output directory; no user data
is read and nothing is written outside it.

  python research/jepa-rust/image_organ/build_corpus.py --out /data/agent-work/tmp/image-organ
"""
import argparse
import fnmatch
import hashlib
import html
import json
import os
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

PER_CLASS = 24
CHROMIUM = os.environ.get("CHROMIUM", "chromium")

ITEMS = ["milk", "eggs", "bread", "coffee", "batteries", "olive oil", "rice", "soap",
         "apples", "pasta", "butter", "cheese", "tomatoes", "chicken", "toothpaste",
         "shampoo", "cereal", "honey", "onions", "yogurt", "chocolate", "flour",
         "orange juice", "dish soap"]
MERCHANTS = ["diesel", "coffee", "groceries", "pharmacy", "books", "hardware", "train",
             "lunch", "dinner", "taxi", "electricity", "internet", "water", "gas",
             "parking", "cinema", "bakery", "hotel", "clothing", "garden", "pet food",
             "tea", "printer ink", "phone"]
AMOUNTS = [12, 40, 7, 125, 3, 68, 22, 90, 15, 250, 8, 33, 57, 19, 120, 45, 6, 80,
           200, 11, 76, 28, 140, 5]
PEOPLE = ["Sara", "Tom", "Ana", "Luis", "Mei", "Omar", "Priya", "Noah", "Elena", "Marco",
          "Julia", "Sam", "Nina", "Diego", "Aisha", "Leo", "Rosa", "Ben", "Chloe", "Ivan",
          "Maya", "Pablo", "Hana", "Alex"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MEET_TIMES = ["09:00", "10:00", "11:30", "14:00", "15:00", "16:30", "18:00", "08:30"]
MEDS = ["insulin", "aspirin", "metformin", "vitamin D", "levothyroxine", "ibuprofen",
        "omeprazole", "amoxicillin", "lisinopril", "atorvastatin", "cetirizine",
        "melatonin"]
MED_TIMES = ["noon", "08:00", "21:00", "07:30", "18:00", "23:00"]
BOOKS = ["Dune", "The Art of Racing in the Rain", "Middlemarch", "Sapiens", "Beloved",
         "Neuromancer", "The Hobbit", "Emma", "1984", "The Left Hand of Darkness",
         "Piranesi", "Klara and the Sun"]

OOV_SOURCES = [
    ("/data/bench/tb/original-tasks/financial-document-processor/documents", "*.jpg", 6),
    ("/data/bench/pandas/doc/source/_static", "*.png", 10),
    ("/data/bench/pandas/web/pandas/static/img/blog", "*.png", 6),
]


def pick(seq, i):
    return seq[i % len(seq)]


def samples(per_class=None):
    """(class id, template, values, setup queries, target query) per sample."""
    per_class = PER_CLASS if per_class is None else per_class
    out = []
    for i in range(per_class):
        item, item2 = pick(ITEMS, i), pick(ITEMS, i + 5)
        out.append(("shopping.add", "add {a} to my shopping list", [item], [],
                    "add %s to my shopping list" % item))
        seeded = [pick(ITEMS, i + k) for k in range(1 + i % 4)]
        out.append(("shopping.list", "what is on my shopping list", [],
                    ["add %s to my shopping list" % s for s in seeded],
                    "what is on my shopping list"))
        out.append(("shopping.bought", "mark {a} as bought", [item],
                    ["add %s to my shopping list" % item],
                    "mark %s as bought" % item))
        out.append(("shopping.remove", "remove {a} from my shopping list", [item2],
                    ["add %s to my shopping list" % item2],
                    "remove %s from my shopping list" % item2))
        amount, merchant = pick(AMOUNTS, i), pick(MERCHANTS, i)
        out.append(("expense.add", "i spent {n} dollars on {b}", [str(amount), merchant],
                    [], "i spent %d dollars on %s" % (amount, merchant)))
        previous = [("i spent %d dollars on %s" % (pick(AMOUNTS, i + k), pick(MERCHANTS, i + k)))
                    for k in range(1 + i % 3)]
        out.append(("expense.total", "how much did i spend", [], previous,
                    "how much did i spend"))
        out.append(("expense.by_merchant", "how much did i spend on {b}", [merchant],
                    previous + ["i spent %d dollars on %s" % (11 + i, merchant)],
                    "how much did i spend on %s" % merchant))
        person, day, when = pick(PEOPLE, i), pick(DAYS, i), pick(MEET_TIMES, i)
        out.append(("schedule.add", "schedule a meeting with {p} on {d} at {t}",
                    [person, day, when], [],
                    "schedule a meeting with %s on %s at %s" % (person, day, when)))
        meetings = ["schedule a meeting with %s on %s at %s"
                    % (pick(PEOPLE, i + k), pick(DAYS, i + k), pick(MEET_TIMES, i + k))
                    for k in range(1 + i % 4)]
        out.append(("schedule.list", "what meetings do i have", [], meetings,
                    "what meetings do i have"))
        med, med_time = pick(MEDS, i), pick(MED_TIMES, i)
        out.append(("meds.add", "log my {m} dose at {t}", [med, med_time], [],
                    "log my %s dose at %s" % (med, med_time)))
        doses = ["log my %s dose at %s" % (pick(MEDS, i + k), pick(MED_TIMES, i + k))
                 for k in range(1 + i % 4)]
        out.append(("meds.list", "what meds did i take", [], doses,
                    "what meds did i take"))
        book, book2 = pick(BOOKS, i), pick(BOOKS, i + 4)
        out.append(("reading.add", "add {bk} to my reading list", [book], [],
                    "add %s to my reading list" % book))
        shelf = ["add %s to my reading list" % pick(BOOKS, i + k) for k in range(1 + i % 4)]
        out.append(("reading.list", "what books am i reading", [], shelf,
                    "what books am i reading"))
    return out


THEMES = {
    "dark": {"bg": "#0f1115", "win": "#161a22", "bar": "#1d222c", "text": "#e6e9ef",
             "dim": "#8b93a3", "line": "#262c38", "user": "#2f6fed", "user_text": "#ffffff",
             "rebar": "#1b202a", "accent": "#7cc4ff", "ok": "#7ee2a8", "warn": "#ffcf6b",
             "bad": "#ff8f8f", "btn": "#2a3140"},
    "light": {"bg": "#eef1f6", "win": "#ffffff", "bar": "#f6f7fa", "text": "#1a1d24",
              "dim": "#6b7280", "line": "#e3e6ec", "user": "#2f6fed", "user_text": "#ffffff",
              "rebar": "#f7f8fb", "accent": "#1f6feb", "ok": "#137a46", "warn": "#8a5a00",
              "bad": "#a11a1a", "btn": "#e8ebf1"},
}


def esc(value):
    return html.escape(str(value), quote=True)


def _money(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return esc(value)
    return ("$%d" % number) if number == int(number) else ("$%.2f" % number)


def record_line(tool, row):
    if tool == "shopping":
        return row.get("item", "?")
    if tool == "expenses":
        return "%s  %s" % (row.get("item", "?"), _money(row.get("amount", "?")))
    if tool == "meetings":
        return "%s  %s %s" % (row.get("who", "?"), row.get("date", ""), row.get("time", ""))
    if tool == "meds":
        return "%s  %s" % (row.get("title", "?"), row.get("time", ""))
    if tool == "books":
        return row.get("title", "?")
    if tool == "facts":
        return "%s: %s" % (row.get("key", "?"), row.get("value", ""))
    return ", ".join("%s=%s" % (k, v) for k, v in row.items()
                     if k not in ("id", "valid_from", "owner", "tenant", "space", "acl"))


def done_line(tool, action, row):
    if tool == "shopping":
        verb = {"create": "Added", "edit": "Updated", "delete": "Removed"}.get(action, "Saved")
        return '%s "%s" in your shopping list.' % (verb, row.get("item", "?"))
    if tool == "expenses":
        return "Recorded %s for %s." % (_money(row.get("amount", "?")), row.get("item", "?"))
    if tool == "meetings":
        return "Scheduled a meeting with %s on %s at %s." % (
            row.get("who", "?"), row.get("date", ""), row.get("time", ""))
    if tool == "meds":
        return "Logged %s at %s." % (row.get("title", "?"), row.get("time", ""))
    if tool == "books":
        return 'Added "%s" to your reading list.' % row.get("title", "?")
    if tool == "facts":
        return "Saved %s." % row.get("key", "?")
    return "Saved."


def confirm_question(tool, action, row):
    row = row or {}
    if tool == "shopping" and action == "edit":
        return 'Mark "%s" as bought?' % row.get("item", "?")
    if tool == "shopping" and action == "delete":
        return 'Remove "%s" from your shopping list?' % row.get("item", "?")
    if tool == "shopping":
        return 'Add "%s" to your shopping list?' % row.get("item", "?")
    if tool == "books":
        return 'Add "%s" to your reading list?' % row.get("title", "?")
    if tool == "meetings":
        return "Schedule a meeting with %s on %s at %s?" % (
            row.get("who", "?"), row.get("date", ""), row.get("time", ""))
    if tool == "meds":
        return "Log %s at %s?" % (row.get("title", "?"), row.get("time", ""))
    if tool == "expenses":
        return "Record %s for %s?" % (_money(row.get("amount", "?")), row.get("item", "?"))
    return "Apply this change?"


def summary_html(resp):
    status, tool = resp.get("status"), resp.get("tool", "")
    action = resp.get("action") or ""
    if status == "pending_confirm":
        return ('<div class="confirm"><div class="ctitle">%s</div>'
                '<div class="hint">This changes your records. Nothing is written until you confirm.</div>'
                '<div class="btns"><span class="yes">Yes</span><span class="no">No</span></div></div>'
                % esc(confirm_question(tool, action, resp.get("record"))))
    if status == "abstain":
        return '<div class="refuse">%s</div>' % esc(
            resp.get("note") or resp.get("reason") or "I cannot do that.")
    if status != "done":
        return '<div class="refuse">%s</div>' % esc(status or "no response")
    if resp.get("aggregate") == "sum":
        return '<div class="total">Total spent: <b>%s</b></div>' % _money(resp.get("sum"))
    rows = resp.get("records") or []
    if rows:
        shown = rows[:6]
        items = "".join("<li>%s</li>" % esc(record_line(tool, r)) for r in shown)
        extra = "" if len(rows) <= len(shown) else (
            '<div class="hint">and %d more</div>' % (len(rows) - len(shown)))
        return ('<ul>%s</ul><div class="count">%d record%s</div>%s'
                % (items, len(rows), "" if len(rows) == 1 else "s", extra))
    if resp.get("record"):
        return '<div class="ok">%s</div>' % esc(done_line(tool, action, resp["record"]))
    return '<div class="ok">Done.</div>'


def render_html(rec):
    theme = THEMES[rec["theme"]]
    width = rec["width"]
    size = rec["font"]
    body = summary_html(rec["response"])
    query = esc(rec["query"])
    return """<!doctype html>
<html><head><meta charset="utf-8"><style>
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%%; }
body { background: %(bg)s; color: %(text)s; font: %(size)dpx/1.45 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif; }
.window { width: %(width)dpx; min-height: 100vh; margin: 0 auto; background: %(win)s;
          display: flex; flex-direction: column; }
.bar { display: flex; align-items: center; gap: 10px; padding: 12px 18px;
       background: %(bar)s; border-bottom: 1px solid %(line)s; }
.brand { font-weight: 650; letter-spacing: .01em; }
.where { margin-left: auto; color: %(dim)s; font-size: %(small)dpx; }
.pill { border: 1px solid %(line)s; border-radius: 999px; padding: 3px 10px;
        color: %(dim)s; font-size: %(small)dpx; }
.chat { flex: 1; padding: 22px 20px; display: flex; flex-direction: column; gap: 16px; }
.msg { max-width: 86%%; border-radius: 14px; padding: 11px 14px; white-space: pre-wrap; }
.user { align-self: flex-end; background: %(user)s; color: %(user_text)s;
        border-bottom-right-radius: 4px; }
.rebar { align-self: flex-start; background: %(rebar)s; border: 1px solid %(line)s;
         border-bottom-left-radius: 4px; width: 86%%; }
.meta { color: %(dim)s; font-size: %(small)dpx; text-transform: uppercase;
        letter-spacing: .09em; margin-bottom: 7px; }
ul { margin: 0; padding-left: 18px; }
li { margin: 2px 0; }
.count { color: %(dim)s; font-size: %(small)dpx; margin-top: 7px; }
.hint { color: %(dim)s; font-size: %(small)dpx; margin-top: 6px; }
.ok { color: %(ok)s; }
.total { font-size: %(big)dpx; }
.refuse { color: %(bad)s; }
.confirm { border: 1px solid %(line)s; border-radius: 10px; padding: 12px; background: %(bar)s; }
.ctitle { font-weight: 600; margin-bottom: 4px; }
.btns { display: flex; gap: 8px; margin-top: 12px; }
.yes, .no { border-radius: 8px; padding: 5px 14px; font-size: %(small)dpx; }
.yes { background: %(user)s; color: %(user_text)s; }
.no { background: %(btn)s; color: %(text)s; }
</style></head><body>
<div class="window">
  <div class="bar"><span class="brand">Rebar</span><span class="pill">new chat</span>
    <span class="where">local &middot; CPU</span></div>
  <div class="chat">
    <div class="msg user">%(query)s</div>
    <div class="msg rebar"><div class="meta">rebar</div>%(body)s</div>
  </div>
</div></body></html>
""" % {"bg": theme["bg"], "win": theme["win"], "bar": theme["bar"], "text": theme["text"],
       "dim": theme["dim"], "line": theme["line"], "user": theme["user"],
       "user_text": theme["user_text"], "rebar": theme["rebar"], "ok": theme["ok"],
       "bad": theme["bad"], "btn": theme["btn"], "width": width, "size": size,
       "small": max(10, size - 2), "big": size + 5, "query": query, "body": body}


def screenshot(html_path, png_path, width):
    proc = subprocess.run(
        [CHROMIUM, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
         "--force-device-scale-factor=1", "--window-size=%d,720" % width,
         "--screenshot=%s" % png_path, "file://%s" % html_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return proc.returncode


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def oov_rows():
    """Real non-Rebar images: document scans and doc-site figures.

    They are the out-of-vocabulary control: none of them is a Rebar chat
    screenshot, so the organ's correct behaviour is to abstain. Only paths,
    sizes and hashes are recorded; the images stay where they are.
    """
    rows = []
    for base, pattern, limit in OOV_SOURCES:
        if not os.path.isdir(base):
            continue
        found = []
        for dirpath, dirs, files in os.walk(base):
            dirs.sort()
            found.extend(os.path.join(dirpath, name) for name in sorted(files)
                         if fnmatch.fnmatch(name, pattern))
        for path in found[:limit]:
            rows.append({
                "id": "none-%02d" % len(rows),
                "class_id": "none",
                "template": "none",
                "values": [],
                "command": "",
                "query": "",
                "tool": None,
                "action": None,
                "response": {},
                "trace": [],
                "theme": None,
                "width": None,
                "font": None,
                "html": None,
                "image": os.path.abspath(path),
                "provenance": "existing local image: " + os.path.relpath(path, "/data/bench"),
                "sha256": sha256(path),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/image-organ")
    ap.add_argument("--per-class", type=int, default=PER_CLASS)
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    images = os.path.join(out, "images")
    pages = os.path.join(out, "html")
    data_root = os.path.join(out, "data")
    for path in (images, pages, data_root):
        os.makedirs(path, exist_ok=True)
    manifest_path = os.path.join(out, "manifest.jsonl")

    import rebartools.tool_ctl as tool_ctl

    rows = []
    seen = {}
    per_class = args.per_class
    started = time.time()
    for index, (class_id, template, values, setup, query) in enumerate(samples(args.per_class)):
        user = "u%04d" % index
        engine_user = tool_ctl.ToolCtl(user=user, data=data_root)
        trace = []
        for step in setup:
            resp = engine_user.handle(step)
            trace.append({"query": step, "response": resp})
            if resp.get("status") == "pending_confirm":
                engine_user.handle("yes")
        response = engine_user.handle(query)
        trace.append({"query": query, "response": response})
        if response.get("status") == "pending_confirm":
            confirmed = engine_user.handle("yes")
            trace.append({"query": "yes", "response": confirmed})
        rng = random.Random(index * 7919 + 17)
        occurrence = seen.get(class_id, 0)
        seen[class_id] = occurrence + 1
        rec = {
            "id": "%s-%02d" % (class_id, occurrence),
            "class_id": class_id,
            "template": template,
            "values": values,
            "command": query,
            "user": user,
            "query": query,
            "tool": response.get("tool"),
            "action": response.get("action"),
            "response": response,
            "trace": trace,
            "theme": "dark" if rng.random() < 0.5 else "light",
            "width": rng.choice([640, 820, 1000]),
            "font": rng.choice([13, 14, 15]),
        }
        rec["html"] = os.path.join("html", rec["id"] + ".html")
        rec["image"] = os.path.join("images", rec["id"] + ".png")
        with open(os.path.join(out, rec["html"]), "w", encoding="utf-8") as fh:
            fh.write(render_html(rec))
        if not args.skip_render:
            code = screenshot(os.path.join(out, rec["html"]), os.path.join(out, rec["image"]),
                              rec["width"])
            if code != 0:
                print("render failed %s exit=%s" % (rec["id"], code), file=sys.stderr)
                continue
            rec["sha256"] = sha256(os.path.join(out, rec["image"]))
        rows.append(rec)
        if index % 20 == 0:
            print("%d/%d %.0fs" % (index + 1, per_class * 13, time.time() - started),
                  file=sys.stderr)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for rec in rows + oov_rows():
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print("wrote %d rendered + %d OOV images to %s in %.0fs"
          % (len(rows), len(oov_rows()), out, time.time() - started))


if __name__ == "__main__":
    main()
