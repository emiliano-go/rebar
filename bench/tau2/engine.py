"""The Rebar engine as a tau2 tool planner.

One :class:`RebarEngine` owns an in-process ``ToolCtl`` registry containing
exactly one tau2 domain's tools.  A turn is planned in two Rebar-native steps
that are both part of the ordinary ``ToolCtl.handle`` surface:

  * route + bind - ``handle(request)`` picks a registered tool and fills its
    declared fields from the request;
  * repair - when the call is missing a required argument, the value is read
    from the conversation ledger (values an earlier tool result printed) by
    the field's own anchor, never from a task answer.

The engine never executes a tau2 tool: tau2's environment owns the database,
so a bound call is returned to the agent, which hands it to tau2's tool call
machinery and feeds the result back into the ledger.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field as dc_field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _mcp_home() -> str:
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return env
    for cand in (
        "/home/eclipse/Documents/GitHub/rebar-mcp",
        os.path.join(os.path.dirname(ROOT), "rebar-mcp"),
    ):
        if os.path.isdir(cand):
            return cand
    return ""


def configure_env(workdir: str) -> None:
    """Seed the process environment the engine reads at import time."""
    os.environ.setdefault("REBAR_MCP_HOME", _mcp_home())
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ.setdefault("REBAR_DECODER", "0")
    lib = os.path.join(ROOT, "core-rs", "target", "release",
                       "librebar_core.so")
    if os.path.exists(lib):
        os.environ.setdefault("REBAR_FASTPATH_LIB", lib)
    os.makedirs(os.path.join(workdir, "data"), exist_ok=True)
    os.environ.setdefault("REBAR_REGISTRY_FILE",
                          os.path.join(workdir, "registry.json"))
    if not os.path.exists(os.environ["REBAR_REGISTRY_FILE"]):
        with open(os.environ["REBAR_REGISTRY_FILE"], "w") as fh:
            json.dump({"tools": []}, fh)
    os.environ.setdefault("REBAR_MCP_ALLOWED_ROOTS", workdir)
    os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")


def _policy_chunks(policy: str) -> list[str]:
    """A policy split into rule-sized units.

    Markdown policies are headings plus bullets, not blank-line blocks: one
    section can hold dozens of rules and a block-level score then belongs to
    none of them.  A bullet (with its indented continuation lines) is the
    unit; a heading is kept as context on the rule that follows it.
    """
    chunks, cur, heading = [], [], ""
    for line in (policy or "").splitlines():
        if line.startswith("#"):
            if cur:
                chunks.append("\n".join(cur))
                cur = []
            heading = line
            continue
        if re.match(r"^\s*[-*]\s+", line) and cur:
            chunks.append("\n".join(cur))
            cur = [line]
        elif line.strip():
            cur.append(line)
        elif cur:
            chunks.append("\n".join(cur))
            cur = []
    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


@dataclass
class Call:
    """A bound tool call the agent can execute in tau2."""

    tool: str
    args: dict
    missing: list[str] = dc_field(default_factory=list)
    raw: dict = dc_field(default_factory=dict)

    def as_tau2(self):
        return self.tool, dict(self.args)


@dataclass
class Plan:
    """What one Rebar turn decided: a call, a correction, or no call."""

    call: Call | None = None
    reply: str | None = None
    routed: str | None = None
    how: str = "route"
    note: str = ""


#: Literal shapes a tool argument can be: an identifier is written the way
#: the domain writes it, not the way the parameter is spelled.
_ID_PATTERNS = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("hash", re.compile(r"#[A-Za-z0-9]+")),
    ("snake", re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")),
    ("upper", re.compile(r"\b[A-Z][A-Z0-9]{3,}\b")),
    ("phone", re.compile(r"\b\+?\d[\d ()-]{8,}\d\b")),
)
_ID_EXCLUDE = (
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^\d+(?:\.\d+)?$"),
)


def _id_candidates(text: str) -> list[tuple[str, int, str]]:
    """Identifier-shaped literals with their position, deduplicated.

    Shape only: an order number, a reservation code, a user handle or an
    email all look like an identifier and none of them is a date or a plain
    number, which are excluded here.
    """
    out, seen = [], set()
    for kind, rx in _ID_PATTERNS:
        for m in rx.finditer(text or ""):
            value = m.group(0)
            if any(x.match(value) for x in _ID_EXCLUDE):
                continue
            if kind == "snake" and not (len(value) >= 8 or
                                       re.search(r"\d", value)):
                continue
            if value.lower() in seen:
                continue
            seen.add(value.lower())
            out.append((value, m.start(), kind))
    return out


def _candidate_score(arg: str, kind: str, value: str, pos: int,
                     text: str, n_missing_ids: int, n_cands: int) -> float:
    """How well one literal fits one parameter, from names and position."""
    words = [w for w in arg.lower().split("_") if w]
    entity = [w for w in words if w not in
              ("id", "ids", "number", "no", "code", "ref", "reference")]
    score = 0.0
    if kind == "email" and "email" in words:
        score += 6
    if kind == "phone" and ("phone" in words or "number" in words):
        score += 5
    if arg.lower().endswith(("_id", "_ids")) or words[-1:] in (["id"], ["ids"]):
        score += 1
        # The entity word has to stand beside the literal, not merely
        # somewhere in the sentence: "cancel my reservation" plus a user id
        # from an earlier result is not a reservation id.
        before = (text or "")[max(0, pos - 45):pos].lower()
        after = (text or "")[pos + len(value):pos + len(value) + 30].lower()
        near = any(re.search(r"\b%s\b" % re.escape(w), before)
                   or re.search(r"\b%s\b" % re.escape(w), after)
                   for w in entity)
        if near:
            score += 3
        if kind == "hash":
            score += 1
        if kind == "snake":
            score += 1
    return score


def _schema_type(meta: dict):
    ty = (meta or {}).get("type")
    if isinstance(ty, list):
        ty = next((x for x in ty if str(x).lower() != "null"), None)
    return str(ty or "").lower()


#: Words that are never an argument value on their own: they are grammar, or
#: the name of the thing being asked for rather than the thing.
_FILLER = frozenset("""
id ids the a an this that these those user said please number order reservation
email date amount item items new old value field parameter tool call
""".split())


def _shape(arg: str, value):
    """Normalize a bound value to the form its parameter name declares.

    A first name is one word, a last name is the last word, a zip code is its
    digits, an email is the address inside the sentence.  These are name-level
    rules about the argument, not about a domain.
    """
    low = str(arg).lower()
    if not isinstance(value, str) or not value.strip():
        return value
    text = value.strip()
    if low.endswith("first_name"):
        return text.split()[0]
    if low.endswith("last_name"):
        return text.split()[-1]
    if "zip" in low or "postal" in low:
        m = re.search(r"\d{3,10}", text)
        return m.group(0) if m else text
    if "email" in low:
        m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
        return m.group(0) if m else text
    if "phone" in low:
        m = re.search(r"\+?\d[\d ()-]{7,}\d", text)
        return m.group(0).strip() if m else text
    return value


def _plausible(arg: str, meta: dict, value) -> bool:
    """Whether a bound value could really be this parameter.

    The extractor is lexical, so it can return the anchor word itself ("the
    order id" -> ``order_id="id"``) or stuff a sentence into an array.  A
    call made with such a value is not a wrong answer, it is a wrong action
    against the database, so an implausible value is treated as missing and
    the agent asks for it instead.
    """
    low = str(arg).lower()
    ty = _schema_type(meta)
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in _FILLER:
            return False
        if "email" in low:
            return bool(re.fullmatch(r"[\w.+-]+@[\w-]+\.[\w.-]+", text))
        if ty == "number":
            return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", text))
        if low.endswith(("_id", "_ids")) or low in ("id", "ids"):
            if len(text.split()) > 2:
                return False       # a clause is not an identifier
            return bool(re.search(r"\d", text)) or len(text) >= 5
        return True
    if isinstance(value, list):
        if not value:
            return False
        elem = {"type": (meta.get("items") or {}).get("type")
                if isinstance(meta.get("items"), dict) else "string"}
        return all(_plausible(arg, elem, x) for x in value[:12])
    if isinstance(value, dict):
        return bool(value)
    return True


def _coerce(value, meta):
    """Coerce a bound field to the parameter's declared JSON type."""
    ty = _schema_type(meta)
    if value is None:
        return None
    if ty in ("integer", "number"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value) if ty == "integer" else value
        text = str(value).strip().replace(",", "")
        try:
            num = float(text)
        except ValueError:
            return value
        return int(num) if ty == "integer" and num.is_integer() else num
    if ty == "boolean":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if ty == "array":
        if isinstance(value, list):
            return value
        try:
            got = json.loads(value) if isinstance(value, str) else value
        except ValueError:
            got = [x.strip() for x in str(value).split(",") if x.strip()]
        return got if isinstance(got, list) else [got]
    if ty == "object":
        if isinstance(value, dict):
            return value
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    if ty == "string" and not isinstance(value, str):
        return str(value)
    return value


#: One engine per (domain, workdir): the registry is process state, so a
#: second agent for the same domain must reuse it instead of registering the
#: same tools twice.
_ENGINES: dict = {}


def get_engine(domain: str, tools: list, workdir: str,
               policy: str = "") -> "RebarEngine":
    key = (domain, os.path.abspath(workdir))
    if key not in _ENGINES:
        _ENGINES[key] = RebarEngine(domain, tools, workdir, policy=policy)
    return _ENGINES[key]


class RebarEngine:
    """One domain's tau2 tools registered in one Rebar engine."""

    def __init__(self, domain: str, tools: list, workdir: str,
                 policy: str = ""):
        self.domain = domain
        self.policy = policy or ""
        self.tools = {t.name: t for t in tools}
        self.workdir = workdir
        configure_env(workdir)
        if os.path.join(ROOT, "tool_system") not in sys.path:
            sys.path.insert(0, os.path.join(ROOT, "tool_system"))
        import engine_inproc  # noqa: F401  (imports ToolCtl in-process)
        from rebar_mcp_server.engine import ToolCtl

        self.data_dir = os.path.join(workdir, "data")
        self.ctl = ToolCtl(user="tau2", data=self.data_dir)
        self.specs: dict[str, dict] = {}
        self.arg_maps: dict[str, dict] = {}
        self.schemas: dict[str, dict] = {}
        self._register_tools()

    # -- registration ------------------------------------------------------
    def _register_tools(self) -> None:
        from specs import allocate_keywords, build_spec, sanitize

        schemas = []
        for name, tool in self.tools.items():
            sch = tool.openai_schema
            sch = sch() if callable(sch) else sch
            fn = sch["function"]
            schemas.append(fn)
        names = [sanitize(fn["name"]) for fn in schemas]
        alloc = allocate_keywords(names)
        for i, fn in enumerate(schemas):
            spec, arg_map, _dropped = build_spec(
                fn, i, alloc[sanitize(fn["name"])])
            archive = os.path.join(self.data_dir, spec["archive"])
            if not os.path.exists(archive):
                with open(archive, "w") as fh:
                    json.dump([], fh)
            resp = self.ctl.register_tool(spec)
            if resp.get("status") != "done":
                raise RuntimeError("could not register tau2 tool %s: %s"
                                   % (spec["name"], json.dumps(resp)[:400]))
            self.specs[spec["name"]] = spec
            self.arg_maps[spec["name"]] = arg_map
            self.schemas[spec["name"]] = fn

    # -- planning ----------------------------------------------------------
    def shortlist(self, text: str):
        """Top tau2 tool for a request the engine did not route to one."""
        try:
            from core_py.schema_surface import bounded_shortlist
            res = bounded_shortlist(text, list(self.schemas.values()), k=3,
                                    expand_to=6)
        except Exception:
            return None
        return self._ranked(res)

    def shortlist_candidates(self, text: str) -> list[str]:
        """Ranked tau2 tool names for a request, best first."""
        try:
            from core_py.schema_surface import bounded_shortlist
            res = bounded_shortlist(text, list(self.schemas.values()), k=3,
                                    expand_to=6)
        except Exception:
            return []
        ranked = sorted(((v, k) for k, v in (res.get("scores") or {}).items()
                         if v > 0), key=lambda kv: (-kv[0], kv[1]))
        return [name for _score, name in ranked if name in self.specs]

    def _ranked(self, res) -> str | None:
        if res.get("decision") != "ok":
            return None
        cands = res.get("candidates") or []
        if not cands:
            return None
        return cands[0] if cands[0] in self.specs else None

    def bind(self, tool: str, request: str, context: str = "") -> Call:
        """Bind one named tool's arguments without re-routing."""
        text = request if not context else request + "\n" + context
        values = {}
        bind_text = request if not context else request + "\n" + context
        try:
            got = self.ctl.extract(text, tool) or {}
            values.update({k: v for k, v in got.items()
                           if not str(k).startswith("_")})
        except Exception:
            pass
        args, missing = self._bind(tool, values)
        self._bind_identifiers(tool, args, missing, text)
        return Call(tool=tool, args=args, missing=missing, raw={})

    def _bind_identifiers(self, tool: str, args: dict, missing: list[str],
                          text: str) -> None:
        """Fill id-shaped parameters from id-shaped literals in the text.

        The extractor reads a value when it follows the parameter's anchor
        word ("reservation id EHGLP3").  People also write the value beside
        the entity instead ("order #W2378156", "I'm emma_kim_9957"), so the
        remaining parameters are matched against the literal shapes in the
        request by entity proximity.  A tie is never resolved by guessing:
        an ambiguous literal leaves the parameter missing and the agent asks.
        """
        if not missing or not text:
            return
        cands = _id_candidates(text)
        # A registered tool's own name is not an identifier the user gave:
        # "[transfer_to_human_agents result]" must never bind as an id.
        names = set()
        for n in self.specs:
            names.update(n.split("_"))
        cands = [c for c in cands if c[0].lower() not in names]
        if not cands:
            return
        props = ((self.schemas.get(tool) or {}).get("parameters")
                 or {}).get("properties") or {}
        used = {str(v).lower() for v in args.values() if v is not None}
        missing_ids = [a for a in missing
                       if a.lower().endswith(("_id", "_ids"))
                       or a.lower() in ("id", "ids")]
        for arg in list(missing):
            meta = props.get(arg) or {}
            best, best_score, tie = None, 0.0, False
            for value, pos, kind in cands:
                if str(value).lower() in used:
                    continue
                score = _candidate_score(arg, kind, value, pos, text,
                                         len(missing_ids), len(cands))
                if score > best_score:
                    best, best_score, tie = value, score, False
                elif score == best_score and score > 0:
                    tie = True
            if best is not None and best_score >= 3 and not tie:
                args[arg] = _coerce(best, meta)
                used.add(str(best).lower())
                missing.remove(arg)

    def _bind(self, tool: str, values: dict) -> tuple[dict, list[str]]:
        fn = self.schemas[tool]
        props = (fn.get("parameters") or {}).get("properties") or {}
        required = (fn.get("parameters") or {}).get("required") or []
        arg_map = self.arg_maps[tool]
        args, missing = {}, []
        for arg, field in arg_map.items():
            meta = props.get(arg) or {}
            if not isinstance(values, dict):
                continue
            value = values.get(field, values.get(arg))
            if value not in (None, "", [], {}):
                value = _coerce(_shape(arg, value), meta)
                if _plausible(arg, meta, value):
                    args[arg] = value
        for arg in required:
            if arg not in args or args[arg] in (None, ""):
                missing.append(arg)
        return args, missing

    def policy_answer(self, request: str, min_score: float = 1.5):
        """The policy paragraph that governs a request, quoted, or None.

        Ordinary BM25 over the policy's paragraphs: a word that appears in
        one rule ("24", "insurance", "certificate") decides more than a
        word every rule uses ("reservation").  It returns the paragraph,
        never an invented answer; the caller quotes it.
        """
        if not self.policy:
            return None
        stop = {"the", "and", "for", "you", "your", "can", "could", "what",
                "with", "that", "this", "have", "from", "would", "please",
                "about", "how", "does", "did", "was", "were", "are", "not",
                "any", "there", "them", "they", "will", "should", "may"}
        words = [w for w in re.findall(r"[a-z0-9]{2,}", (request or "").lower())
                 if w not in stop]
        if not words:
            return None
        paras, toks = [], []
        for para in _policy_chunks(self.policy):
            if len(para.split()) < 5:
                continue
            paras.append(para)
            toks.append(re.findall(r"[a-z0-9]{2,}", para.lower()))
        if not paras:
            return None
        n = len(paras)
        df = {}
        for tk in toks:
            for w in set(tk):
                df[w] = df.get(w, 0) + 1
        best, best_score = None, 0.0
        for text, tk in zip(paras, toks):
            tf = {}
            for w in tk:
                tf[w] = tf.get(w, 0) + 1
            dl = len(tk) or 1
            avg = sum(len(t) for t in toks) / n or 1
            score = 0.0
            for w in set(words):
                f = tf.get(w)
                if not f:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                score += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * dl / avg))
            if score > best_score:
                best, best_score = text, score
        if best is None or best_score < min_score:
            return None
        return best

    def plan(self, request: str, context: str = "") -> Plan:
        """One ``handle`` turn: route, bind, and report what is missing.

        The route comes from ``handle``; the arguments come from
        ``extract`` on the same request, because binding is a reading of
        the sentence and does not depend on a record having been written.
        A record the store did write is merged on top: it carries the
        engine's own parsed values, already typed.
        """
        r = self.ctl.handle(request)
        tool = r.get("tool")
        how = "route"
        if tool not in self.specs:
            # The engine may route to one of its own capabilities (currency,
            # calculator, docs, ...) that this caller did not offer.  The
            # offered toolset is the universe of this turn, so the turn is
            # re-read against it: a deterministic, catalogue-bounded
            # shortlist over exactly the tau2 tools decides the candidate.
            picked = self.shortlist(request)
            if picked is None:
                return Plan(reply=None, routed=tool,
                            note=str(r.get("reason") or r.get("note") or ""))
            tool, how = picked, "shortlist"
            r = dict(r, tool=tool)
        values = {}
        bind_text = request if not context else request + "\n" + context
        try:
            # Routing reads the user's own words; binding may also read the
            # observations this conversation already produced, because an id
            # printed by an earlier call is a value the user does not have to
            # repeat.  The two texts are kept separate for exactly that
            # reason: a tool name in a result must not re-route the turn.
            got = self.ctl.extract(bind_text, tool) or {}
            values.update({k: v for k, v in got.items()
                           if not str(k).startswith("_")})
        except Exception:
            pass
        record = r.get("record")
        if isinstance(record, dict):
            values.update(record)
        args, missing = self._bind(tool, values)
        self._bind_identifiers(tool, args, missing, bind_text)
        call = Call(tool=tool, args=args, missing=missing, raw=r)
        return Plan(call=call, routed=tool, how=how,
                    note=str(r.get("reason") or r.get("status") or ""))


def _bind_identifiers_for_test(args, missing, text):
    """The identifier pass without a registry (used by the unit tests)."""
    class _E:
        schemas = {"tool": {"parameters": {"properties": {}}}}
        specs = {}

    _E._bind_identifiers = RebarEngine._bind_identifiers
    _E()._bind_identifiers("tool", args, missing, text)
