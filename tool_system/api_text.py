"""Text plumbing for the API: statements, keys, compaction, extraction.

Split out of rebar_api.py; imported back there so existing paths
(`rebar_api.extract_user_text`, `rebar_api.COMPACTION_MARK`, ...) hold.
"""
from core_py import observe
import json
import math
import os
import re
import sys
import time

from core_py.voice_lines import has, join_with, money, month_name, plain_name, say



def _diagram_envelope(text):
    """Re-emit mermaid fences as JSON-marked diagram blocks: the native
    harness renders ```diagram {"type":"diagram","mermaid":...} fences as
    rendered diagrams, enabling text -> diagram -> text answers. Plain
    OpenAI consumers still see the full mermaid source inside the JSON."""
    def repl(m):
        return ("```diagram\n"
                + json.dumps({"type": "diagram", "mermaid": m.group(1)},
                             ensure_ascii=False)
                + "\n```")
    return re.sub(r"```mermaid[^\n]*\n([\s\S]*?)\n```", repl, text)


# Answer-text scaffolding: the compact trace/ui tail a showcase driver once
# pasted after the prose. The structured fields (message.trace, message.ui)
# are the dashboard's, and stay untouched; only a copy inside `content` is
# removed. The tail is located by the first marker and cut once, not matched
# with `.*\]\s*$`: that pattern re-scanned the rest of the text at every
# candidate, so 1.24 MB of crafted text cost 25 s (quadratic - an 8 MB body
# would cost minutes). The first marker is where the old pattern cut anyway.
_TRACE_MARK_RE = re.compile(r"---\s*trace:")
_UI_MARK_RE = re.compile(r"---\s*ui:\s*\[")


def _cut_tail(text, marker):
    m = marker.search(text)
    return text[:m.start()].rstrip() if m else text


def _cut_ui_tail(text):
    # the old pattern needed a closing bracket, so an unclosed "ui: [" in
    # ordinary prose was kept; keep that, but find the bracket linearly
    m = _UI_MARK_RE.search(text)
    if m and text.find("]", m.end()) >= 0:
        return text[:m.start()].rstrip()
    return text


def strip_answer_scaffolding(text):
    """Drop a trailing `--- trace: ... --- ui: [...]` copy from answer text.

    The trace and the UI cards belong on the structured fields the harness
    renders; a customer reads the answer, not the machinery that produced
    it. Idempotent, and a clean answer is returned unchanged.
    """
    if not isinstance(text, str) or not text:
        return text
    out = _cut_ui_tail(_cut_tail(text, _TRACE_MARK_RE))
    out = out.rstrip()
    if out.endswith("---"):
        before = out[:-3]
        if before and before[-1].isspace():
            out = before.rstrip()
    return out if out != text else text


_SURROGATE_RE = re.compile("[\ud800-\udfff]")
MAX_JSON_DEPTH = 64


def reject_json_constant(name):
    """Refuse NaN/Infinity, which Python's json accepts but JSON does not.

    If they got through, the value would be echoed back by json.dumps as the
    bare tokens NaN/Infinity: a response no strict client can parse. A 400
    saying what arrived is the honest answer.
    """
    raise ValueError("invalid JSON constant %s" % name)


def json_body_problem(value, max_depth=MAX_JSON_DEPTH):
    """Why this parsed JSON cannot be a request body, or None.

    Three shapes are legal JSON but poison everything downstream: a string
    with an unpaired surrogate cannot be encoded as UTF-8 (the log, the MCP
    client's stdin and the archives all write UTF-8), a deeply nested value
    overflows the recursive serialisers that echo it back, and a non-finite
    float (1e999 parses to infinity although the literal Infinity is
    refused) is re-emitted by json.dumps as a bare token no strict client
    can parse. All are refused here, at the one door every route shares.

    Iterative on purpose: a recursive walk would hit the very stack limit a
    hostile 10k-deep body aims for.
    """
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > max_depth:
            return "body nested more than %d levels deep" % max_depth
        if isinstance(item, str):
            if _SURROGATE_RE.search(item):
                return "body contains an unpaired surrogate escape"
        elif isinstance(item, float):
            if not math.isfinite(item):
                return "body contains a non-finite number"
        elif isinstance(item, dict):
            for key, val in item.items():
                stack.append((key, depth + 1))
                stack.append((val, depth + 1))
        elif isinstance(item, (list, tuple)):
            for val in item:
                stack.append((val, depth + 1))
    return None


def _say(kind, text, limit=4000):
    """Bounded human log line.

    The full echo of every reply is what turned a 2000 turn bench into 9.7 MB
    of journal, so the gist is capped and the whole thing is opt-in. The
    structured line from handle_one_request carries the facts (code, ms, tool,
    request id); this line carries the sentence a person reads.
    """
    s = str(text)
    if not observe.enabled("trace"):        # what a person wrote or read: only its length
        s = "[%d chars]" % len(s)
    elif len(s) > limit:
        s = "%s ... [%d chars]" % (s[:limit], len(s))
    # A log line must never take a turn down. JSON permits escaped lone
    # surrogates (``"\ud800"``), and the stderr stream is strict UTF-8, so
    # echoing such text verbatim raised UnicodeEncodeError inside the turn.
    # backslashreplace keeps the evidence and always encodes.
    s = s.encode("utf-8", "backslashreplace").decode("utf-8")
    sys.stderr.write("%s rebar-api %s: %s\n"
                     % (time.strftime("%H:%M:%S"), kind, s))


def _date_text(raw, month_only=False):
    """One date shape for every answer: Dec 8, 2026, Mar 2020, or 2020.

    A stored timestamp carries a day, a stated-since window carries only the
    precision the sentence had (the first of the month), and a year-only
    statement carries January first. Callers that cannot prove a day pass
    month_only, so the renderer never turns "since 2019" into a day.
    """
    s = str(raw or "")
    if len(s) < 4:
        return ""
    year = s[:4]
    if len(s) < 7:
        return year
    try:
        month = int(s[5:7])
    except ValueError:
        return year
    if not 1 <= month <= 12:
        return year
    label = month_name(month, True)
    if not month_only and len(s) >= 10 and s[8:10].isdigit() \
            and s[8:10] != "00":
        return say(None, "date.medium", month=label, day=int(s[8:10]),
                   year=year)
    return say(None, "date.month_year", month=label, year=year)


_REPEAT_SUBJECT_RE = re.compile(r"\b(\w+)(\s+is)\s+\1\s+is\b", re.I)
_REPEAT_IS_RE = re.compile(r"\bis\s+is\b", re.I)
_SPACE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])(?=\s|$|[)\]}\"'])")


def _tidy_fragment(text):
    """One voice before a fragment is composed into an answer.

    A value arrives from a summariser or an archive and can carry the seams of
    the sentence it was cut from: a subject repeated against its own copula
    ("HTTP is HTTP is ..."), a doubled "is", or a space left before the full
    stop. Repairing each fragment where it is joined keeps the sweep off the
    finished answer, so markdown, code spans and citations are never touched.
    """
    s = str(text or "")
    s = _REPEAT_SUBJECT_RE.sub(r"\1\2", s)
    s = _REPEAT_IS_RE.sub("is", s)
    s = _SPACE_PUNCT_RE.sub(r"\1", s)
    return s


def _since_date(rec):
    """Since when a stated fact has been true, when the sentence said so.

    A fact taught as "my home town is montevideo since 2019" began before this
    conversation, and the window the record carries says so. Answering "your home
    town is montevideo" takes the person's words for the date and then drops
    them, which reads as an engine that did not listen.
    """
    raw = str((rec or {}).get("stated_since") or "")
    if len(raw) < 10:
        return ""
    if raw[5:10] == "01-01":
        # they said a year, so a month nobody mentioned is not invented back
        return raw[:4]
    return _date_text(raw, month_only=True)


def _since(rec):
    """The "saved since" words that follow a value, or nothing."""
    since = _since_date(rec)
    return say(None, "record.since", date=since) if since else ""


# Store bookkeeping: who may see a record and when it was written. It stays on
# the record for API metadata and traces; a reply never prints it, because
# "Owner: default, Space: personal:default" is not something a person asked.
INTERNAL_FIELDS = frozenset({"id", "owner", "space", "tenant", "acl",
                             "valid_from"})


def _is_internal(key):
    return key in INTERNAL_FIELDS or str(key).startswith("_")


def _money_plain(value, currency=None):
    """An amount with two decimals, and its currency when the record states it."""
    return money(value, currency)


def _day_word(raw):
    """A stored date as a person says it: "today" when it is the current day,
    otherwise the date. Empty when the value carries no day."""
    s = str(raw or "")
    if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-":
        try:
            import datetime as _dt
            from core_py.shared_words import base_date
            if _dt.date.fromisoformat(s[:10]) == base_date():
                return say(None, "date.today")
        except (ValueError, ImportError):
            pass
    return _date_text(s)


def _confirm_md(rec):
    """A saved record as a short confirmation: the name, then its values.

    "Coffee, 4.50, today." No field labels and no bookkeeping; every value is
    the stored one, and a date reads "today" only when it is today.
    """
    rec = rec or {}
    item = str(rec.get("item") or "").strip()
    title = str(rec.get("title") or "").strip()
    name = str(rec.get("name") or "").strip()
    subject = item or title or name
    if subject:
        subject = subject[:1].upper() + subject[1:]
    parts = [subject] if subject else []
    currency = rec.get("currency")
    for k in sorted(rec):
        if k in ("item", "title", "name", "currency") or _is_internal(k):
            continue
        v = rec[k]
        if isinstance(v, bool):
            if v:
                parts.append(_field_label(k))
            continue
        if isinstance(v, (dict, list)) or not isinstance(v, (str, int, float)) \
                or str(v).strip() == "":
            continue
        if k == "amount":
            parts.append(_money_plain(v, currency))
        elif isinstance(v, str) and len(v) >= 10 and v[4:5] == "-" \
                and v[7:8] == "-":
            day = _day_word(v)
            if day:
                parts.append(day)
        else:
            parts.append(str(v))
    if not parts:
        return say(None, "record.nothing")
    return say(None, "record.end", sentence=join_with(parts, "list.plain"))


def _kv_md(rec, gone=False):
    """One record as a plain sentence: Milk is on your shopping list
    (marked bought).

    Bookkeeping fields are never printed (see INTERNAL_FIELDS). A stated
    "since" is the person's own words, so it stays.
    """
    rec = rec or {}
    item = str(rec.get("item") or "").strip()
    title = str(rec.get("title") or "").strip()
    name = str(rec.get("name") or "").strip()
    subject = item or title or name
    if subject:
        subject = subject[:1].upper() + subject[1:]

    consumed = {"id", "item", "title", "name"} | set(INTERNAL_FIELDS)
    if rec.get("currency") and "amount" in rec:
        # the amount is already printed as money ("USD 15.00"), so the
        # currency beside it would be the same word twice
        consumed.add("currency")
    if item and "amount" in rec:
        base = say(None, "record.cost", subject=subject,
                   money=_money_plain(rec["amount"], rec.get("currency")))
        consumed.add("amount")
    elif item:
        base = say(None, "record.was_on_list" if gone else "record.on_list",
                   subject=subject)
    elif subject:
        base = say(None, "record.was_saved" if gone else "record.is_saved",
                   subject=subject)
    else:
        base = ""

    details = []
    for k in sorted(rec):
        if k in consumed or _is_internal(k):
            continue
        v = rec[k]
        if isinstance(v, (dict, list)) or not isinstance(v, (str, int, float)) \
                or str(v) == "":
            continue
        label = _field_label(k)

        def detail(value):
            details.append(say(None, "record.detail", label=label,
                               value=value))
        if k == "amount" and rec.get("currency"):
            detail(money(v, rec["currency"]))
        elif k == "stated_since":
            since = _since_date(rec)
            if since:
                detail(since)
        elif isinstance(v, bool):
            detail(say(None, "table.yes" if v else "table.no"))
        elif isinstance(v, str) and len(v) >= 10 and v[4] == "-" \
                and v[7] == "-":
            detail(_date_text(v))
        else:
            if k in ("city", "who", "location", "item", "title", "name",
                     "customer", "product") and isinstance(v, str) and v:
                v = v[:1].upper() + v[1:]
            detail(v)

    if not base:
        if not details:
            return say(None, "record.nothing")
        base = details.pop(0)
        base = base[:1].upper() + base[1:]
    if details:
        return say(None, "record.details", base=base,
                   details=join_with(details, "list.plain"))
    return say(None, "record.end", sentence=base)


def _field_label(key):
    """The label of a known field; an unknown one is the schema's own name."""
    if has("field." + key):
        return say(None, "field." + key)
    return key.replace("_", " ").title()


COMPACTION_MARK = "acting as a compaction engine"


def _offer_commands():
    """The offer vocabulary, read from the one artifact both sides share.

    api_text renders the buttons and core_py handles the typed words, so the
    file is the contract between them; a missing file degrades to no extra
    offers rather than breaking every answer.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "core_py", "offer_vocabulary.json")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get("commands") or []
    except (OSError, ValueError):
        return []


_MACHINE_PREFIXES = ("time sampled while preparing turn",
                     "generate the session title")


def compaction_checkpoint(messages):
    """Mechanical checkpoint for DSH's compaction requests. The model cannot
    condense semantics, but the raw conversation rides in the request: the
    human turns and recent answers are preserved verbatim (truncated) in the
    exact section structure the harness requires, so a compaction of a REBAR
    session never loses content."""
    humans, answers = [], []
    for m in messages or []:
        role = (m.get("role") or "").lower()
        c = str(m.get("content") or "").strip()
        if not c or COMPACTION_MARK in c:
            continue
        if c.lower().startswith(_MACHINE_PREFIXES):
            continue
        (humans if role == "user" else answers if role == "assistant" else []).append(c)

    def uniq(seq, n):
        out = []
        for x in seq:
            if x not in out:
                out.append(x)
            if len(out) >= n:
                    break
        return out

    def bullet(x, cap=400):
        x = " ".join(x.split())
        return ("- %s" % x) if len(x) <= cap else ("- %s..." % x[:cap])

    L = ["## Primary Request and Intent",
         bullet(humans[0], 500) if humans else "- (none)",
         "",
         "## Key Technical Concepts",
         "- (none)",
         "",
         "## Files and Code",
         "- (none)",
         "",
         "## Errors and Fixes",
         "- (none)",
         "",
         "## Pending Jobs",
         "- (none)",
         "",
         "## Current Work"]
    recent = uniq(humans[-8:], 5)
    for h in recent:
        L.append(bullet("Human: " + h))
    for a in uniq(answers[-5:], 3):
        L.append(bullet("Assistant: " + a))
    if not humans and not answers:
        L.append("- (none)")
    L += ["", "## Next Step", "- (none)", "", "## Critical Context"]
    mids = [h for h in humans[1:] if h not in recent]
    for h in uniq(mids, 10):
        L.append(bullet(h, 300))
    if not mids:
        L.append("- (none)")
    return "\n".join(L)


DSH_NOTICE_RE = re.compile(r"^\s*time sampled while preparing turn\b", re.I)


SYS_REM_RE = re.compile(r"^\s*<system-reminder>.*</system-reminder>\s*$",
                        re.I | re.S)

# Notices the harness injects as extra user-role texts besides the reminder
# wrapper and the blanket statement:
#   * the runtime-context snapshot (working directory, sandbox, GUI URL) is a
#     user-role text with no wrapper at all, and answering it made every such
#     turn answer the context instead of the question;
#   * the blanket statement has no trailing period in the spelled-out text.
RUNTIME_CONTEXT_RE = re.compile(r"^\s*current runtime context\b", re.I)
BLANKET_NOTICE_RE = re.compile(r"^\s*the blanket statement still applies\b", re.I)


def extract_user_text(messages):
    # The harness appends its per-turn time notice AFTER the user's text as
    # another user-role message; picking the last one verbatim answered the
    # notice ("Ready.") and silently dropped the user's actual command.
    # Skip every harness notice; fall back to one only when nothing else
    # exists (handle() then answers it directly, as the DSH flow expects).
    notice = None
    # A harness stamps each turn with its Session id (a trailing
    # `[rebar-session:<id>]` section added by the REBAR UI plugin), so the
    # engine can keep one turn log per conversation. It is metadata, never
    # part of the request: strip it before the text reaches the pipeline.
    session_id = None
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):  # OpenAI multimodal shape
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        c = _normalize(c or "")
        if SYS_REM_RE.match(c):
            # a wrapped user-role message is NEVER the human's command:
            # per-turn time notices, runtime context, AGENTS.md, skill
            # catalogs and compaction checkpoints all ride this wrapper.
            # Keep one only as the last-resort fallback so handle()
            # answers a reminder-only turn gracefully.
            if notice is None:
                notice = re.sub(
                    r"<system-reminder>|</system-reminder>", "", c).strip()
            continue
        if DSH_NOTICE_RE.match(c) or RUNTIME_CONTEXT_RE.match(c) \
                or BLANKET_NOTICE_RE.match(c):
            if notice is None:
                notice = c
            continue
        c, found = _strip_session_mark(c)
        if found is not None and session_id is None:
            session_id = found
        return c
    notice = notice or ""
    return _strip_session_mark(notice)[0] if notice else ""


def extract_user_images(messages):
    """Extract OpenAI multimodal `image_url` parts from the active user turn.

    Supports both standard OpenAI shapes:
      - `{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`
      - `{"type": "image_url", "image_url": "data:image/...;base64,..."}`
      - `{"type": "input_image", "image_url": "..."}`
    Returns a list of image URL/path strings (empty list when no images are attached).
    """
    for m in reversed(messages or []):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            images = []
            text_parts = []
            for part in c:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("image_url", "input_image", "image"):
                    raw = part.get("image_url") if "image_url" in part else part.get("url")
                    if isinstance(raw, dict):
                        url = raw.get("url")
                    else:
                        url = raw
                    if isinstance(url, str) and url.strip():
                        images.append(url.strip())
                elif isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
            if images:
                return images
            joined = _normalize(" ".join(text_parts))
            if SYS_REM_RE.match(joined) or DSH_NOTICE_RE.match(joined) \
                    or RUNTIME_CONTEXT_RE.match(joined) \
                    or BLANKET_NOTICE_RE.match(joined):
                continue
            return []
        if isinstance(c, str):
            norm = _normalize(c)
            if SYS_REM_RE.match(norm) or DSH_NOTICE_RE.match(norm) \
                    or RUNTIME_CONTEXT_RE.match(norm) \
                    or BLANKET_NOTICE_RE.match(norm):
                continue
            return []
    return []


SESSION_MARK_RE = re.compile(r"\[rebar-session:([^\]]*)\]\s*$")


def _strip_session_mark(text):
    """Remove a trailing Session stamp; return (text, id or None)."""
    if not text:
        return text, None
    match = SESSION_MARK_RE.search(text)
    if match is None:
        return text, None
    return text[:match.start()].rstrip(), match.group(1) or None


def session_id_of(messages):
    """The Session id a stamped turn carries, or None for an unstamped one."""
    for m in reversed(messages or []):
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        found = _strip_session_mark(_normalize(c or ""))[1]
        if found is not None:
            return found
    return None


def _normalize(text):
    # Chat front-ends wrap paths in backticks and words in bold; both break the
    # engine's regexes (a trailing backtick makes the path fail os.path.exists,
    # "**Read**" breaks the verb spacing). Strip paired backticks and
    # double-asterisk bold only - single asterisks (math like 2*3) survive.
    text = re.sub(r"`+([^`]*)`+", r"\1", text)
    text = re.sub(r"\*{2,}([^*]+)\*{2,}", r"\1", text)
    return text




def ui_metadata(r, text=""):
    """handle() dict -> renderable affordances for a chat harness. The
    OpenAI-compatible body stays valid; the harness reads message.ui.

    Policy: the model already knows WHY it answered, so the metadata
    states the source instead of guessing.
      * cite   - the answer came from an archive file ("what you're
                 looking for is here": label is the file, path opens it)
                 or from the Totem notes layer
      * button - a next message the gates already understand: confirm /
                 decline for a pending mutation, the user's own command
                 narrowed by a candidate's date for an ambiguity, a tool
                 name to break a route tie, help for a refusal
      * hint   - the intent decoder repaired the phrasing (proposed_by)
    Every button sends a bare command; the payload replays through
    handle() like any typed message, so nothing here can bypass the
    confirm gates or the validators."""
    if not isinstance(r, dict):
        return []
    st = r.get("status")
    ui = []
    if st == "pending_confirm":
        ui.append({"kind": "button", "label": say(None, "ui.confirm"),
                   "send": "confirm", "style": "primary"})
        ui.append({"kind": "button", "label": say(None, "ui.decline"),
                   "send": "decline", "style": "muted"})
    elif st == "abstain":
        reason = r.get("reason")
        if reason == "ambiguous":
            for cand in (r.get("candidates") or [])[:4]:
                label = str(cand)
                if text and " (" in label:
                    # the user's own command narrowed by this record's
                    # date resolves to exactly one record - verified:
                    # "cancel the meeting with Sam (2026-12-07)" hits
                    # the specific delete gate
                    send = "%s%s" % (text, label[label.index(" ("):])
                else:
                    send = label
                ui.append({"kind": "button", "label": label,
                           "send": send, "style": "choice"})
        elif reason == "tool_ambiguous":
            for name in (r.get("candidates") or [])[:4]:
                ui.append({"kind": "button",
                           "label": say(None, "ui.use", name=plain_name(name)),
                           "send": str(name), "style": "choice"})
        elif reason == "no_tool":
            ui.append({"kind": "button", "label": say(None, "ui.show_help"),
                       "send": "help", "style": "muted"})
            # The two exits a refusal can honestly offer: look it up, or the
            # words were wrong. Their labels and typed equivalents come from
            # core_py/offer_vocabulary.json - the same artifact the handler
            # reads - so a button and typing its word are one request.
            for entry in _offer_commands():
                ui.append({"kind": "button",
                           "label": entry.get("label", entry.get("send")),
                           "send": entry.get("send"),
                           "style": "choice"})
    if r.get("tool") == "web" and r.get("source"):
        ui.append({"kind": "cite", "label": say(None, "ui.web_cite", query=r.get("query", "")),
                   "path": r.get("source"), "detail": say(None, "ui.live_fetch")})
    elif r.get("tool") == "docs" and r.get("source"):
        src = r.get("source")
        label = os.path.basename(str(src)) or str(src)
        ui.append({"kind": "cite", "label": label, "path": src,
                   "detail": r.get("subject") or ""})
    elif r.get("source") in ("totem", "fact-rescue"):
        ui.append({"kind": "cite", "label": say(None, "ui.notes"),
                   "detail": say(None, "ui.notes_detail")})
    if r.get("downloads"):
        # A file the engine made for this answer: the harness downloads it
        # from its path; nothing here can be pointed anywhere the engine did
        # not just write it.
        for d in r["downloads"]:
            if not isinstance(d, dict) or not d.get("path"):
                continue
            ui.append({"kind": "download",
                       "label": d.get("label")
                       or say(None, "ui.download", format=str(
                           d.get("format") or say(None, "ui.file")).upper()),
                       "path": d["path"], "format": d.get("format")})
    if r.get("export_offer"):
        # The list came with an offer; the buttons are bare commands the
        # gates already understand, replayed like typed messages.
        ui.append({"kind": "button", "label": "CSV",
                   "send": "download the last list as csv",
                   "style": "choice"})
        ui.append({"kind": "button", "label": "XLSX",
                   "send": "download the last list as xlsx",
                   "style": "choice"})
    if r.get("proposed_by"):
        ui.append({"kind": "hint",
                   "label": say(None, "ui.hint_learned"
                             if r.get("proposed_by") == "learned repair"
                             else "ui.hint_decoder")})
    return ui
