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
for _p in (ROOT, os.path.join(ROOT, "tool_system")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_py.argument_binding import (bind_identifiers, plausible_value,
                                     shape_value)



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


def _schema_type(meta: dict):
    ty = (meta or {}).get("type")
    if isinstance(ty, list):
        ty = next((x for x in ty if str(x).lower() != "null"), None)
    return str(ty or "").lower()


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
        self._planner = None
        self._planner_tried = False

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
        self._write_grammar()

    def _write_grammar(self) -> None:
        """Give the neural decoder this catalogue's call templates.

        Without them the decoder is constrained to the bundled registry's
        grammar, so on a tau2 turn it can only say "none" or a call to a
        tool that is not offered - the fire rate measured before this was
        1 in 13 turns.  The descriptor is the same shape the BFCL adapter
        exports: verb, tool name, the tool's own claimed keywords as the
        route handle, and its field anchors.
        """
        if (os.environ.get("TAU2_DECODER_MODE") or "off").strip() == "off":
            return
        desc = []
        for name, spec in self.specs.items():
            toks = [t for t in name.split("_") if t]
            desc.append({
                "verb": toks[0] if toks else "call",
                "name": name,
                "handle": " ".join(k for k in spec.get("keywords", [])
                                   if len(k) >= 4)[:120],
                "anchors": {f: ft.split("@", 1)[1]
                            for f, ft in (spec.get("fields") or {}).items()
                            if "@" in ft},
            })
        path = os.path.join(self.workdir, "grammar.json")
        with open(path, "w") as fh:
            json.dump({"bench": desc}, fh)
        os.environ["REBAR_GRAMMAR_TEMPLATES"] = path

    # -- neural fallback ---------------------------------------------------
    def planner(self):
        """The FunctionPlanner head when the run asks for the whole model.

        Opt-in through TAU2_PLANNER=1 because it needs torch and the trained
        head; when it is off (or unavailable) the engine is the rules path
        alone and nothing changes.
        """
        if self._planner_tried:
            return self._planner
        self._planner_tried = True
        if (os.environ.get("TAU2_PLANNER") or "0").strip() != "1":
            return None
        model_dir = os.path.join(ROOT, "model")
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        try:
            from function_planner import FunctionPlanner
            ckpt = os.environ.get("REBAR_FUNCTION_PLANNER_CKPT") or None
            self._planner = FunctionPlanner(ckpt=ckpt)
        except Exception as exc:  # a missing head is a documented fallback
            self._planner_error = "%s: %s" % (type(exc).__name__, exc)
            self._planner = None
        return self._planner

    def _planner_call(self, request: str, values: dict, rule: Call | None):
        """Merge the planner's call for this request with the rule binding.

        The planner decides which tool and which argument values it can
        point at; the rule pass keeps what it already bound.  The merged call
        is returned even when incomplete, so the agent asks for the missing
        arguments of the neural choice instead of a different tool.
        """
        planner = self.planner()
        if planner is None:
            return None
        # The planner's context is bounded: it reads the shortlist for this
        # request (at most its own max_tools), not every tool in the domain.
        # A 512-token window otherwise truncates the tail of a 14-tool
        # catalogue and the truncated tools can never be selected.
        cands = self.shortlist_candidates(request)[:8] or list(self.specs)[:8]
        try:
            calls = planner.generate(
                request, [self.schemas[n] for n in cands])
        except Exception:
            return None
        for entry in calls or []:
            for name, neural_args in entry.items():
                if name not in self.specs:
                    continue
                props = ((self.schemas[name].get("parameters") or {})
                         .get("properties") or {})
                args = dict(rule.args) if rule is not None and rule.tool == name else {}
                for arg, value in (neural_args or {}).items():
                    if arg in args:
                        continue
                    if plausible_value(arg, props.get(arg) or {}, value):
                        args[arg] = value
                required = (self.schemas[name].get("parameters") or {}).get(
                    "required") or []
                missing = [a for a in required if a not in args]
                return Call(tool=name, args=args, missing=missing, raw={})
        return None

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
        remaining parameters are matched by the core's identifier binder,
        which never resolves a tie by guessing: an ambiguous literal leaves
        the parameter missing and the agent asks.
        """
        if not missing or not text:
            return
        props = ((self.schemas.get(tool) or {}).get("parameters")
                 or {}).get("properties") or {}
        fields = {arg: "value@" + arg for arg in missing if arg in props}
        names = set()
        for n in self.specs:
            names.update(n.split("_"))
        for filled in bind_identifiers(fields, args, text, exclude=names):
            if filled in missing:
                missing.remove(filled)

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
                value = _coerce(shape_value(arg, value), meta)
                if plausible_value(arg, meta, value):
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

    #: Decoder activation counters, shared by every engine in the process:
    #: attempts, non-empty proposals, proposals that parsed to a call, and
    #: ones the agent actually used.
    DECODER_STATS = {"attempts": 0, "proposals": 0, "valid": 0, "used": 0,
                     "errors": 0}

    def plan(self, request: str, context: str = "") -> Plan:
        """Plan a turn, optionally letting the neural decoder speak first.

        TAU2_DECODER_MODE selects the policy:

          off   - rules only (the control);
          fill  - the decoder is consulted every turn and its call replaces
                  the rule one when the rules have no call or lack arguments;
          first - the decoder's valid call wins even over a complete rule call.

        It is consulted on every turn in both modes - not only after a
        refusal - which is exactly the gating this measures.
        """
        mode = (os.environ.get("TAU2_DECODER_MODE") or "off").strip().lower()
        rule = self._plan_rules(request, context)
        if mode not in ("fill", "first"):
            return rule
        prop = self._decoder_proposal(request)
        if prop is None:
            return rule
        _prop_text, prop_plan = prop
        if mode == "first" or rule.call is None or rule.call.missing:
            self.DECODER_STATS["used"] += 1
            prop_plan.how = ("decoder" if mode == "first"
                             else prop_plan.how + "+decoder")
            if rule.call is not None and prop_plan.call is not None:
                for k, v in rule.call.args.items():
                    prop_plan.call.args.setdefault(k, v)
                prop_plan.call.missing = [
                    a for a in prop_plan.call.missing
                    if a not in prop_plan.call.args]
            return prop_plan
        return rule

    def _decoder_proposal(self, request: str):
        """The neural decoder's proposal for this turn, as a plan or None."""
        from organ import decoder
        self.DECODER_STATS["attempts"] += 1
        try:
            if (os.environ.get("TAU2_DECODER_PROMPT") or "0") == "1":
                # Schema-conditioned v2 path: the prompt carries the rendered
                # tau2 specs, so the decoder reads the offered catalogue
                # instead of guessing it from the grammar alone.
                from organ.render import build_prompt
                prompt = build_prompt(
                    request, [self.specs[n] for n in self.specs])
                prop = decoder.decode_prompt(prompt)
            else:
                prop = decoder.decode(request)
        except Exception:
            self.DECODER_STATS["errors"] += 1
            return None
        if not prop:
            return None
        self.DECODER_STATS["proposals"] += 1
        plan = self._plan_rules(prop, "")
        if plan.call is None:
            return None
        self.DECODER_STATS["valid"] += 1
        return prop, plan

    def _plan_rules(self, request: str, context: str = "") -> Plan:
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
        if missing:
            neural = self._planner_call(request, values, call)
            if neural is not None:
                call, how = neural, how + "+planner"
        return Plan(call=call, routed=tool, how=how,
                    note=str(r.get("reason") or r.get("status") or ""))

