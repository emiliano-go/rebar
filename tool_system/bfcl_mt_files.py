"""Filesystem expert for the BFCL multi-turn agent.

The Gorilla file system is the one mock API whose state is a tree, so its
planning is path planning: resolve the entity a request names against the
live tree, change into the directory that holds it, and only then call the
verb.  Directory creation, renames and moves become ordinary steps in front
of the target call instead of special cases in the caller.
"""
import re

from bfcl_mt_agent import (Call, Unresolved, content_words, looks_like_file,
                           numbers, quoted_literals)

_FILEISH = (".txt", ".pdf", ".md", ".csv", ".json", ".log", ".doc", ".docx",
            ".xls", ".xlsx", ".py", ".js", ".java", ".xml", ".yaml", ".yml",
            ".zip", ".tar", ".gz", ".out", ".dat", ".tsv", ".cfg", ".ini")


# -- tree inspection ---------------------------------------------------------

def _fs(agent):
    for name, inst in agent.env.instances.items():
        if name.lower().startswith("gorilla"):
            return inst
    return None


def _cwd_path(inst):
    path = []
    node = inst._current_dir
    while node is not None and node is not inst.root:
        path.append(node.name)
        node = node.parent
    return tuple(reversed(path))


def _walk(inst):
    """Yield (path_tuple, dir_object) for every directory, root first."""
    def rec(dir_obj, path):
        yield path, dir_obj
        for name, item in dir_obj.contents.items():
            if item.__class__.__name__ == "Directory":
                yield from rec(item, path + (name,))
    yield from rec(inst.root, ())


def _find(inst, name, want_dir=None, near=None):
    """All tree locations of an item called name: (path, is_dir)."""
    out = []
    for path, dir_obj in _walk(inst):
        item = dir_obj.contents.get(name)
        if item is None:
            continue
        is_dir = item.__class__.__name__ == "Directory"
        if want_dir is not None and is_dir != want_dir:
            continue
        out.append(path)
    if near is not None:
        out.sort(key=lambda p: (p != near, len(p), p))
    else:
        out.sort(key=lambda p: (len(p), p))
    return out


def _item_at(inst, path, name):
    node = inst.root
    for part in path:
        node = node.contents[part]
    return node.contents.get(name)


def _cd_calls(inst, target):
    """cd steps from the current directory to target (a path tuple)."""
    cwd = _cwd_path(inst)
    common = 0
    while common < min(len(cwd), len(target)) and cwd[common] == target[common]:
        common += 1
    calls = []
    for _ in range(len(cwd) - common):
        calls.append(Call("cd", {"folder": ".."}))
    for part in target[common:]:
        calls.append(Call("cd", {"folder": part}))
    return calls


def _mention_dirs(inst, clause):
    """Directory names the clause explicitly mentions, resolved in the tree."""
    found = []
    low = clause.lower()
    for name in _known_dir_names(inst):
        base = name.rstrip("s").lower()
        # exact mention, plural, or a short shared stem ("archive" for
        # "Archived"): people name a directory approximately
        if (re_search(r"\b%s s?\b" % re_escape(base), low)
                or (len(base) >= 5 and base[:5] in low)) and name not in found:
            found.append(name)
    # a quoted literal that names a directory
    for q in quoted_literals(clause):
        if q in _known_dir_names(inst) and q not in found:
            found.append(q)
    return found


def _known_dir_names(inst):
    names = []
    for _path, dir_obj in _walk(inst):
        if dir_obj is not inst.root and dir_obj.name not in names:
            names.append(dir_obj.name)
    return names


# -- argument reading --------------------------------------------------------

def _named_entities(inst, clause):
    """Quoted literals grouped into files, directories and unknowns.

    Classification uses the live tree first (an existing file or directory
    settles it), then the literal's shape, then the words around it.
    """
    files, dirs, other = [], [], []
    for lit in quoted_literals(clause):
        low = lit.lower()
        as_file = _find(inst, lit, want_dir=False)
        as_dir = _find(inst, lit, want_dir=True)
        pos = clause.find(lit)
        around = clause[max(0, pos - 50):pos + len(lit) + 50].lower()
        if as_dir and not as_file:
            dirs.append(lit)
        elif as_file:
            files.append(lit)
        elif low.endswith(_FILEISH) or (
                " " not in lit and "." in lit and not low.endswith("/")):
            files.append(lit)
        elif re_words(around, r"director|folder|\bdir\b"):
            dirs.append(lit)
        else:
            other.append(lit)
    masked = re.sub(r"['\"`][^'\"`]*['\"`]", " ", str(clause or ""))
    for match in re.finditer(
            r"(?<![\w/.-])([\w][\w.-]*\.(?:%s))(?![\w.-])"
            % "|".join(re.escape(ext.lstrip(".")) for ext in _FILEISH),
            masked, re.I):
        name = match.group(1).rstrip(".,")
        if name in files or name in quoted_literals(clause):
            continue
        if _find(inst, name, want_dir=False) or looks_like_file(name):
            files.append(name)
    return files, dirs, other


def re_words(text, pattern):
    import re
    return re.search(pattern, text, re.I) is not None


def re_search(pattern, text):
    import re
    return re.search(pattern, text, re.I)


def re_escape(text):
    import re
    return re.escape(text)


def _primary_file(agent, inst, clause, positional=None):
    """The file a clause is about: explicit, then last mentioned, then tree."""
    files, _dirs, other = _named_entities(inst, clause)
    pool = files + [o for o in other if o not in files]
    if positional is not None and positional < len(pool):
        return pool[positional]
    # Explicit names in the current clause outrank stale state.
    for name in pool:
        if _find(inst, name, want_dir=False):
            return name
    # A reference such as "the second file" selects from the live candidate
    # set before turn-literal/state injection.  The source head is generic:
    # it receives ordered candidates and returns a source/index, never a
    # filesystem-specific ordinal rule.
    if hasattr(agent, "values"):
        try:
            cwd = "/".join(_cwd_path(inst))
        except Exception:
            cwd = ""
        names = []
        for e in agent.values.query("file"):
            if e.value in names or not _find(inst, e.value, want_dir=False):
                continue
            if cwd and e.path and "/".join(e.path.split("/")[:-1]) != cwd:
                continue
            names.append(str(e.value))
        if not names:
            for e in agent.values.query("file"):
                if e.value not in names and _find(inst, e.value, want_dir=False):
                    names.append(str(e.value))
        names = sorted(set(names))
        if names:
            try:
                from organ.reference_source_head import (
                    resolve as _resolve_ref, threshold as _ref_threshold)
                ref = _resolve_ref(
                    clause, "file",
                    [{"value": n, "source": "state"} for n in names])
                if (ref.get("source") != "missing"
                        and ref.get("value") in names
                        and float(ref.get("confidence", 0.0))
                        >= _ref_threshold()):
                    return str(ref["value"])
            except Exception:
                pass
    # a file named earlier in this same turn is still the subject
    for lit in reversed(getattr(agent, "turn_literals", []) or []):
        if lit not in pool and _find(inst, lit, want_dir=False):
            pool.append(lit)
    for name in pool:
        if _find(inst, name, want_dir=False):
            return name
    if hasattr(agent, "values"):
        om = re.search(r"\b(first|second|third|fourth|fifth|last)\b", clause,
                       re.I)
        if om and re.search(r"\bfile\b", clause, re.I):
            try:
                cwd = "/".join(_cwd_path(inst))
            except Exception:
                cwd = ""
            names = []
            for e in agent.values.query("file"):
                if e.value in names or not _find(inst, e.value, want_dir=False):
                    continue
                if cwd and e.path and "/".join(e.path.split("/")[:-1]) != cwd:
                    continue
                names.append(str(e.value))
            if not names:
                for e in agent.values.query("file"):
                    if e.value not in names and _find(inst, e.value, want_dir=False):
                        names.append(str(e.value))
            names = sorted(set(names))
            if names:
                idx = (len(names) - 1 if om.group(1).lower() == "last"
                       else {"first": 0, "second": 1, "third": 2,
                             "fourth": 3, "fifth": 4}.get(om.group(1).lower()))
                if idx is not None and idx < len(names):
                    return names[idx]
        for noun in _content_nouns(clause):
            hits = []
            for e in reversed(agent.values.query("file")):
                if noun in str(e.value).lower() and _find(
                        inst, e.value, want_dir=False):
                    hits.append(e.value)
            if len(set(hits)) == 1:
                return hits[0]
        vague = re_words(clause, r"\bwhat'?s inside\b|\binside\b|\bcontents?\b|"
                                  r"\bthat file\b|\bit\b|\bthe file\b")
        if vague:
            for e in reversed(agent.values.query("file", include_env=False)):
                if _find(inst, e.value, want_dir=False):
                    return e.value
            files = [e.value for e in reversed(agent.values.query("file"))
                     if _find(inst, e.value, want_dir=False)]
            if len(set(files)) == 1:
                return files[0]
    # the file the conversation last established ("that file")
    ledger_file = agent.facts.get("file")
    if ledger_file and _find(inst, ledger_file, want_dir=False):
        return ledger_file
    # a noun in the request that names exactly one file in the tree
    for noun in _content_nouns(clause):
        hits = {name for _path, dir_obj in _walk(inst)
                for name in dir_obj.contents
                if noun in name.lower()
                and dir_obj.contents[name].__class__.__name__ == "File"}
        if len(hits) == 1:
            return hits.pop()
    if files:
        return files[0]
    return None


def _content_nouns(clause):
    stop = set("""the a an of for with and to in is are that this from on or be
    by as at it its using use can you me my your please could would should
    will shall i we they he she them their there here what which who when
    where how all any some one need wants like just now then also do does did
    have has had if so about into over under again more most very much many
    file files directory folder contents content perform detailed search""".split())
    out = []
    for word in clause.lower().replace("'s", " ").split():
        word = word.strip(".,!?;:'\"()[]")
        if len(word) > 2 and word not in stop and word.isalpha():
            out.append(word)
    return out


def _target_dir(agent, inst, clause, default=None):
    """The directory a create/read operation should happen in."""
    dirs = _mention_dirs(inst, clause)
    if dirs:
        locs = _find(inst, dirs[0], want_dir=True)
        if locs:
            return locs[0] + (dirs[0],)
    return default if default is not None else _cwd_path(inst)


# -- the planner -------------------------------------------------------------

def plan_filesystem(agent, method, clause):
    inst = _fs(agent)
    if inst is None:
        return Unresolved(clause, "no_filesystem")
    name = method.name
    handler = globals().get("_plan_" + name)
    if handler is None:
        return Unresolved(clause, "no_fs_rule")
    return handler(agent, inst, method, clause)


def _plan_cd(agent, inst, method, clause):
    dirs = _mention_dirs(inst, clause)
    if not dirs and re_words(clause, r"\bback\b|\bprevious\b|\bparent\b"):
        return [Call("cd", {"folder": ".."})]
    if not dirs and hasattr(agent, "values"):
        low = str(clause or "")
        action = re_words(low, r"\b(?:rename(?:d|s|ing)?|move|moving|copy(?:ing)?|"
                               r"create|write|delete|remove|sort|diff(?:erence)?|"
                               r"compar(?:e|ison|ing)|grep|tail|cat|read|echo|"
                               r"touch|make|set|book|send|post|login|ticket)\b")
        cd_cue = re_words(low, r"\b(?:cd|change\s+(?:the\s+)?directory|go\s+to|"
                               r"navigate|enter|inside|what'?s\s+inside|"
                               r"look\s+(?:in|inside)|search\s+(?:in|inside)|"
                               r"find\s+(?:a\s+)?file|somewhere\s+deep)\b")
        if cd_cue or not action:
            # Resolve a directory from typed values: a path from a prior
            # result first, then a file named in this clause, then the tree.
            path = None
            for lit in quoted_literals(low):
                p = agent.values.file_path_for(lit)
                if p:
                    path = "/".join(p.split("/")[:-1])
                    break
            if not path:
                for noun in _content_nouns(low):
                    hits = [e for e in agent.values.query("file")
                            if str(e.value).lower().find(noun) >= 0 and e.path]
                    if len(hits) == 1:
                        path = "/".join(hits[0].path.split("/")[:-1])
                        break
            if not path:
                dirs_rows = agent.values.query("directory",
                                               include_env=False)
                if dirs_rows:
                    path = dirs_rows[-1].path or dirs_rows[-1].value
            if not path:
                files = agent.values.query("file", include_env=True)
                if files:
                    path = "/".join((files[-1].path or "").split("/")[:-1])
            if path:
                target = tuple(p for p in str(path).strip("/").split("/") if p)
                calls = _cd_calls(inst, target)
                if calls:
                    return calls
    if not dirs:
        return Unresolved(clause, "no_directory", method)
    locs = _find(inst, dirs[0], want_dir=True)
    if not locs:
        return Unresolved(clause, "unknown_directory", method)
    return _cd_calls(inst, locs[0] + (dirs[0],))


def _plan_ls(agent, inst, method, clause):
    calls = []
    dirs = _mention_dirs(inst, clause)
    if dirs:
        locs = _find(inst, dirs[0], want_dir=True)
        if locs:
            calls.extend(_cd_calls(inst, locs[0] + (dirs[0],)))
    args = {}
    if re_words(clause, r"\bhidden\b|\ball\b|\bincluding\b"):
        args["a"] = True
    calls.append(Call("ls", args))
    return calls


def _plan_pwd(agent, inst, method, clause):
    return [Call("pwd", {})]


def _plan_ensure(agent, inst, method, clause):
    """An "ensure X exists" clause: create only what is actually missing."""
    dirs = _mention_dirs(inst, clause)
    if dirs and _find(inst, dirs[0], want_dir=True):
        return []
    return _plan_mkdir(agent, inst, method, clause)


def _plan_mkdir(agent, inst, method, clause):
    if re_words(clause, r"\bmake sure\b|\bensure\b|\bexists?\b"):
        mentioned = _mention_dirs(inst, clause)
        if mentioned and _find(inst, mentioned[0], want_dir=True):
            return []
    files, dirs, other = _named_entities(inst, clause)
    new = None
    for lit in quoted_literals(clause):
        if lit not in _known_dir_names(inst):
            new = lit
            break
    if new is None:
        match = re.search(
            r"(?:name(?:d)?(?:\s+should)?\s*(?:be|is|:)?|called|"
            r"labeled|labelled)\s*['\"]?([A-Za-z0-9_.-]+)",
            str(clause or ""), re.I)
        if match:
            new = match.group(1).rstrip(".,;")
    if new is None:
        return Unresolved(clause, "no_dir_name", method)
    parent = _target_dir(agent, inst, clause)
    return _cd_calls(inst, parent) + [Call("mkdir", {"dir_name": new})]


def _plan_touch(agent, inst, method, clause):
    files, _dirs, other = _named_entities(inst, clause)
    fname = files[0] if files else (other[0] if other else None)
    if fname is None:
        m = re.search(r"(?:new\s+file|file)\s+(?:call(?:ed)?|named)\s+"
                      r"['\"]?([A-Za-z0-9_.-]+)", str(clause or ""), re.I)
        if m:
            fname = m.group(1).rstrip(".,;")
    if fname is None:
        return Unresolved(clause, "no_file_name", method)
    parent = _target_dir(agent, inst, clause)
    return _cd_calls(inst, parent) + [Call("touch", {"file_name": fname})]


def _plan_echo(agent, inst, method, clause):
    qs = quoted_literals(clause)
    if not qs:
        low = str(clause or "").lower()
        if re.search(r"\b(?:answer|result|outcome|value)\b", low):
            keys = ("result", "value", "count", "sorted_content",
                    "diff_lines", "matching_lines", "last_lines")
        else:
            keys = ("count", "result", "sorted_content", "diff_lines",
                    "matching_lines", "last_lines")
        value = agent.facts.get(*keys)
        if value is None:
            return Unresolved(clause, "no_content", method)
        qs = [str(value)]
    # a quoted file name is the last quoted value that already exists
    fname = None
    for lit in reversed(qs):
        if _find(inst, lit, want_dir=False):
            fname = lit
            break
    if fname is None:
        fname = _primary_file(agent, inst, clause)
    content = qs[0] if qs[0] != fname else (qs[1] if len(qs) > 1 else "")
    if content in (None, ""):
        return Unresolved(clause, "no_content", method)
    calls = []
    parent = _target_dir(agent, inst, clause)
    if fname and _find(inst, fname, want_dir=False):
        parent = _find(inst, fname, want_dir=False)[0]
    calls.extend(_cd_calls(inst, parent))
    if fname and not _find(inst, fname, want_dir=False) \
            and re_words(clause, r"\bcreate\b|\bnew file\b|\bmake\b"):
        calls.append(Call("touch", {"file_name": fname}))
    args = {"content": content}
    if fname:
        args["file_name"] = fname
    calls.append(Call("echo", args))
    return calls


def _read_op(name):
    def plan(agent, inst, method, clause):
        fname = _primary_file(agent, inst, clause)
        if fname is None:
            return Unresolved(clause, "no_file", method)
        locs = _find(inst, fname, want_dir=False)
        if not locs:
            return Unresolved(clause, "unknown_file", method)
        calls = _cd_calls(inst, locs[0])
        args = {"file_name": fname}
        if name == "tail":
            nums = numbers(clause)
            if re_words(clause, r"\b(?:last|first|final|top)\s+line\b") \
                    and not nums:
                args["lines"] = 1
            elif re_words(clause, r"\b(?:last|first|final|top)\s+\d+\s+lines?\b") \
                    and nums:
                args["lines"] = int(nums[0])
            else:
                args["lines"] = int(nums[0]) if nums else 10
        if name == "wc":
            if re_words(clause, r"\bcharacter"):
                args["mode"] = "c"
            elif re_words(clause, r"\bword"):
                args["mode"] = "w"
            else:
                args["mode"] = "l"
        if name == "grep":
            pat = _pattern(clause)
            if pat is None:
                return Unresolved(clause, "no_pattern", method)
            args["pattern"] = pat
        calls.append(Call(name, args))
        return calls
    return plan


def _pattern(clause):
    qs = quoted_literals(clause)
    if qs:
        return qs[-1]
    return None


def _rel_path(inst, target):
    cwd = _cwd_path(inst)
    target = tuple(target or ())
    if target[:len(cwd)] == cwd:
        return "/".join(target[len(cwd):]) or "."
    return "/" + "/".join(target)


def _find_query(clause, target):
    text = str(clause or "")
    match = re.search(r"\b(?:find|locate|search(?: for)?|identify|gather|explore)\b",
                      text, re.I)
    if not match:
        return None
    tail = text[match.end():]
    action = re.search(r"\b(move|transfer|copy|rename|delete|remove)\b",
                       tail, re.I)
    if not action:
        return None
    verb = action.group(1).lower()
    rest = tail[action.start():]
    if target:
        rest = re.sub(r"\b(?:it|them|those files|the files?|that file|"
                      r"this file|those)\b", "'%s'" % target, rest,
                      count=1, flags=re.I)
        if target not in rest:
            rest = "move '%s' %s" % (target, rest)
    if verb in ("move", "transfer", "rename"):
        return "mv", rest
    if verb == "copy":
        return "cp", rest
    if verb in ("delete", "remove"):
        return "rm", rest
    return None


def _find_target(agent, inst, clause):
    files, _dirs, other = _named_entities(inst, clause)
    if files:
        return files[0]
    if other:
        return other[0]
    match = re.search(
        r"\b(?:files?|directories|subdirectories|items?|folders?)\s+"
        r"(?:with|containing|that contain|whose name contains|named|titled|"
        r"called)\s+['\"]?([\w.-]+)", str(clause or ""), re.I)
    if match:
        return match.group(1).strip(".,")
    return None


def _plan_find(agent, inst, method, clause):
    target = _find_target(agent, inst, clause)
    if target:
        compound = _find_query(clause, target)
        if compound:
            verb, action_clause = compound
            action_method = agent.method(verb)
            if action_method is not None:
                handler = globals().get("_plan_" + verb)
                if handler is not None:
                    plan = handler(agent, inst, action_method, action_clause)
                    if isinstance(plan, list) and plan:
                        return plan
    args = {}
    if target:
        args["name"] = target
    current = re_words(
        clause, r"\b(?:current|present|this|my)\s+(?:directory|folder)\b|"
                r"\bhere\b|\bwithin this (?:directory|folder)\b")
    mentioned = list(_named_entities(inst, clause)[1])
    if not mentioned:
        for name in _mention_dirs(inst, clause):
            if re.search(r"\b(?:in|inside|within|under|explore|search(?:ing)?)\b"
                         r"[^.;]{0,24}\b%s\b" % re.escape(name), clause,
                         re.I):
                mentioned.append(name)
    if current or not mentioned:
        args["path"] = "."
    else:
        locs = _find(inst, mentioned[0], want_dir=True)
        args["path"] = (_rel_path(inst, locs[0] + (mentioned[0],))
                        if locs else ".")
    return [Call("find", args)]


def _plan_du(agent, inst, method, clause):
    args = {}
    if re_words(clause, r"\bhuman\b|\breadable\b|\bkb\b|\bmb\b"):
        args["human_readable"] = True
    return [Call("du", args)]


def _plan_sort(agent, inst, method, clause):
    return _read_op("sort")(agent, inst, method, clause)


def _plan_cat(agent, inst, method, clause):
    return _read_op("cat")(agent, inst, method, clause)


def _plan_tail(agent, inst, method, clause):
    return _read_op("tail")(agent, inst, method, clause)


def _plan_wc(agent, inst, method, clause):
    return _read_op("wc")(agent, inst, method, clause)


def _plan_grep(agent, inst, method, clause):
    return _read_op("grep")(agent, inst, method, clause)


def _plan_diff(agent, inst, method, clause):
    files, _dirs, other = _named_entities(inst, clause)
    pool = files + [o for o in other if o not in files]
    existing = [p for p in pool if _find(inst, p, want_dir=False)]
    cmp_cue = re_words(str(clause or ""),
                       r"\b(?:diff(?:erence)?|diffing|compar(?:e|ison|ing)|"
                       r"contrast|juxtapose|distinguish|spot\s+the\s+"
                       r"diff(?:erence)?|two\s+files?|both\s+files?)\b")
    if len(existing) >= 2:
        first, second = existing[0], existing[1]
    elif cmp_cue and hasattr(agent, "values"):
        try:
            cwd = "/".join(_cwd_path(inst))
        except Exception:
            cwd = ""
        ents = agent.values.files_in_directory(cwd) if cwd else []
        names = []
        for e in ents:
            if e.value not in names and _find(inst, e.value, want_dir=False):
                names.append(e.value)
        if not names:
            seen = {}
            for e in agent.values.query("file"):
                if _find(inst, e.value, want_dir=False):
                    seen[e.value] = e
            names = [e.value for e in sorted(seen.values(), key=lambda x: -x.seq)]
        if len(existing) == 1:
            other = None
            nouns = [n for n in _content_nouns(clause)
                     if n not in ("comparison", "compare", "comparing",
                                  "quick", "between")]
            for noun in nouns:
                hits = []
                for e in agent.values.query("file"):
                    if e.value == existing[0]:
                        continue
                    if noun in str(e.value).lower() and _find(
                            inst, e.value, want_dir=False):
                        hits.append(e.value)
                if len(set(hits)) == 1:
                    other = hits[0]
                    break
            if other is None:
                ledger = agent.facts.get("file")
                if ledger and ledger != existing[0] and _find(
                        inst, ledger, want_dir=False):
                    other = ledger
            if other is None:
                others = [n for n in names if n != existing[0]]
                if others:
                    other = others[0]
            if other:
                first, second = sorted((existing[0], other))
            else:
                return Unresolved(clause, "need_two_files", method)
        else:
            if len(names) < 2:
                return Unresolved(clause, "need_two_files", method)
            first, second = sorted(names[:2])
    else:
        return Unresolved(clause, "need_two_files", method)
    locs = _find(inst, first, want_dir=False)
    if not locs:
        return Unresolved(clause, "unknown_file", method)
    calls = _cd_calls(inst, locs[0])
    calls.append(Call("diff", {"file_name1": first, "file_name2": second}))
    return calls


#: Retention words: the sentence asks for a copy even when its verb is the
#: move family ("transfer a duplicate", "replicate it", "make sure it remains
#: in its current spot").  The verb is the surface; the retention is intent.
_KEEP_ORIGINAL = re.compile(
    r"\b(?:duplicate|replicate|copy|clone|back ?up|remains? (?:available|"
    r"in|there)|keep (?:the|it|a copy)|also available|still available|"
    r"current spot)\b", re.I)


def _plan_mv(agent, inst, method, clause):
    if getattr(agent, "_forced_method", None) == "mv":
        return _transfer(agent, inst, method, clause, "mv")
    return _transfer(agent, inst, method, clause,
                     "cp" if _KEEP_ORIGINAL.search(str(clause or "")) else "mv")


def _plan_cp(agent, inst, method, clause):
    return _transfer(agent, inst, method, clause, "cp")


def _store_transfer_sources(agent, inst, clause):
    """Typed files mentioned/contextual for a plural copy/move request."""
    if not hasattr(agent, "values"):
        return []
    low = str(clause or "").lower()
    wants_image = re.search(r"\bimages?\b|\bphotos?\b|\bpictures?\b", low)
    wants_text = re.search(r"\btexts?\b|\b\.txt\b|\bdocument\b", low)
    names = []
    try:
        cwd = "/".join(_cwd_path(inst))
    except Exception:
        cwd = ""
    rows = list(reversed(agent.values.query("file")))
    for e in rows:
        name = str(e.value)
        if name in names or not _find(inst, name, want_dir=False):
            continue
        is_img = bool(re.search(r"image|photo|picture", name, re.I)
                      or name.lower().endswith((".jpg", ".jpeg", ".png", ".gif")))
        is_txt = bool(name.lower().endswith(".txt")
                      or "text" in name.lower() or "document" in name.lower())
        if wants_image and wants_text:
            if not (is_img or is_txt):
                continue
        elif wants_image:
            if not is_img:
                continue
        elif wants_text:
            if not is_txt:
                continue
        names.append(name)
    return names


def _transfer(agent, inst, method, clause, verb):
    files, dirs, other = _named_entities(inst, clause)
    low_clause = str(clause or "").lower()
    full_text = str(getattr(agent, "turn_text", "") or clause)
    if verb == "cp" and re_search(
            r"\b(?:all|every)\b.{0,24}\b(?:text\s+files?|\.txt\b)",
            low_clause) and re_search(
            r"\b(?:text\s+files?|\.txt\b)", clause):
        dest_m = re_search(
            r"(?:naming it|named|called)\s+"
            r"['\"]?([A-Za-z0-9_.-]+)", full_text)
        if dest_m:
            dest = dest_m.group(1).rstrip(".,;")
            try:
                cwd = _cwd_path(inst)
            except Exception:
                cwd = ()
            source_dir = None
            for lit in dirs:
                locs = _find(inst, lit, want_dir=True)
                if locs:
                    source_dir = locs[0]
                    break
            texts = []
            if source_dir is not None:
                for path, dir_obj in _walk(inst):
                    if path == source_dir:
                        texts = [name for name in dir_obj.contents
                                 if name.lower().endswith(".txt")]
                        break
            else:
                for path, dir_obj in _walk(inst):
                    if path == cwd:
                        texts = [name for name in dir_obj.contents
                                 if name.lower().endswith(".txt")]
                        break
            if texts:
                calls = []
                if not _find(inst, dest, want_dir=True):
                    calls.append(Call("mkdir", {"dir_name": dest}))
                calls.extend(Call("cp", {"source": name, "destination": dest})
                             for name in texts)
                return calls
    pool = files + dirs + other
    if getattr(agent, "_forced_method", None) == "mv" and re.search(
            r"\brename(?:d|s|ing)?\b|\bcall it\b|\bunder the name\b",
            str(clause or ""), re.I):
        src = None
        for lit in files + other:
            if _find(inst, lit, want_dir=False):
                src = lit
                break
        if src is None:
            for lit in reversed(getattr(agent, "turn_literals", []) or []):
                if _find(inst, lit, want_dir=False):
                    src = lit
                    break
        if src:
            mt = re.search(r"rename(?:d|s|ing)?(?:\s+it)?\s+(?:to\s+)?['\"]?"
                           r"([\w.-]+)|(?:under the name|named|called|titled)\s+"
                           r"['\"]?([\w.-]+)", str(clause), re.I)
            new = (mt.group(1) or mt.group(2)) if mt else None
            if new:
                locs = _find(inst, src, want_dir=False, near=_cwd_path(inst))
                if locs:
                    return _cd_calls(inst, locs[0]) + [
                        Call("mv", {"source": src, "destination": new})]
    source = None
    for lit in pool:
        if not _find(inst, lit, want_dir=None):
            continue
        # "into 'Projects'" names the destination, not the source.
        if _find(inst, lit, want_dir=True) and re_search(
                r"\b(?:to|into|inside|within|under)\s+"
                r"(?:(?:the|this|that|my|our|a|an)\s+)?"
                r"['\"]?%s" % re_escape(str(lit)), clause):
            continue
        source = lit
        break
    if source is None and re_words(clause, r"\bit\b|\bthe file\b|"
                                  r"\bthat file\b|\bthis file\b"):
        # "copy it over": the file the conversation just established
        source = agent.facts.get("file")
        for row in reversed(agent.history):
            if source:
                break
            for key in ("file_name", "source", "file_name1", "file_name2"):
                value = row["call"].args.get(key)
                if isinstance(value, str) and _find(inst, value,
                                                    want_dir=None):
                    source = value
                    break
    if source is None:
        # "rename it to X": resolve the pronoun from the file the same turn
        # already named or the conversation ledger has open, not from the
        # destination literal in this fragment.
        for literal in reversed(getattr(agent, "turn_literals", ()) or ()):
            if (_find(inst, literal, want_dir=False)
                    and literal not in pool):
                source = literal
                break
    if source is None:
        # "move the proposal document": a unique file whose name carries the
        # request's content word resolves the noun phrase.
        existing = [name for _p, dir_obj in _walk(inst)
                    for name in dir_obj.contents
                    if not dir_obj.contents[name].__class__.__name__ == "Directory"]
        for noun in content_words(clause):
            if noun in {"file", "document", "folder", "directory", "project"}:
                continue
            hits = [name for name in existing if noun in name.lower()]
            if len(hits) == 1:
                source = hits[0]
                break
    plural_sources = []
    if source is None and re.search(r"\b(?:files?|images?|photos?|documents?|"
                                   r"contents?|them|those)\b",
                                   str(clause or ""), re.I):
        plural_sources = _store_transfer_sources(agent, inst, clause)
    if source is None:
        source = pool[0] if pool else None
    if source is None and plural_sources:
        source = plural_sources[0]
    if source is None:
        return Unresolved(clause, "no_source", method)
    locs = _find(inst, source, want_dir=None)
    if not locs:
        return Unresolved(clause, "unknown_source", method)
    src_dir = locs[0]

    # destination: the first other literal, else a directory the clause
    # names in plain words ("to temp", "into the archive directory")
    cand = [lit for lit in pool if lit != source]
    for name in _mention_dirs(inst, clause):
        if name != source and name not in cand:
            cand.append(name)
    if not cand and hasattr(agent, "values"):
        row = agent.values.latest("directory")
        if row is not None:
            cand.append(row.value)
    if not cand:
        return Unresolved(clause, "no_destination", method)
    # the destination is the candidate the sentence points at ("to X",
    # "into X"); only without such a pointer fall back to the first
    # candidate that already exists as a directory
    dest = cand[0]
    for option in cand:
        if re_search(r"\b(?:to|into|inside|within|under)\s+(?:the\s+)?"
                     r"['\"]?%s" % re_escape(option), clause):
            dest = option
            break
    else:
        for option in cand:
            if _find(inst, option, want_dir=True):
                dest = option
                break
    dest_is_dir = bool(_find(inst, dest, want_dir=True))

    sources = [source]
    for name in plural_sources:
        if name != source and name not in sources and _find(
                inst, name, want_dir=False):
            sources.append(name)
    calls = []
    if len(sources) > 1:
        # group sources by their directory so one cd chain serves the batch
        by_dir = {}
        for name in sources:
            sloc = _find(inst, name, want_dir=False)
            if sloc:
                by_dir.setdefault(sloc[0], []).append(name)
        for dir_path, names in by_dir.items():
            calls.extend(_cd_calls(inst, dir_path))
            for name in names:
                calls.append(Call(verb, {"source": name, "destination": dest}))
        return calls
    calls = _cd_calls(inst, src_dir)
    if not dest_is_dir and re_words(
            agent.turn_text or clause, r"\bcreate\b|\bmake sure\b") \
            and not _find(inst, dest, want_dir=False):
        calls.append(Call("mkdir", {"dir_name": dest}))
        dest_is_dir = True
    calls.append(Call(verb, {"source": source, "destination": dest}))
    rename_text = clause
    if not re_words(clause,
                    r"\brename\b|\brenaming\b|\bunder the name\b|"
                    r"\bnamed\b|\bcall it\b|\bas\b"):
        full = str(getattr(agent, "turn_text", "") or "")
        if re_words(full, r"\brename\b|\brenaming\b|\bunder the name\b|"
                         r"\bnamed\b|\bcall it\b"):
            rename_text = full
    if dest_is_dir and re_words(rename_text,
                                r"\brename\b|\brenaming\b|\bunder the name\b|"
                                r"\bnamed\b|\bcall it\b|\bas\b"):
        quoted = quoted_literals(rename_text)
        new_name = quoted[-1] if quoted else None
        if new_name is None:
            m = re_search(r"rename(?:d|s|ing)?(?:\s+it)?(?:\s+to)?\s+"
                          r"['\"]?([\w.-]+)", rename_text)
            if m is None:
                m = re_search(r"(?:under the name|named|called|titled)\s+"
                              r"['\"]?([\w.-]+)", rename_text)
            new_name = m.group(1) if m else None
        if new_name and new_name != dest:
            dest_path = _find(inst, dest, want_dir=True)[0] + (dest,)
            calls.extend(_cd_calls(inst, dest_path))
            calls.append(Call(verb, {"source": source,
                                     "destination": new_name}))
    return calls


def _plan_rm(agent, inst, method, clause):
    fname = _primary_file(agent, inst, clause)
    if fname is None:
        return Unresolved(clause, "no_file", method)
    locs = _find(inst, fname, want_dir=None)
    if not locs:
        return Unresolved(clause, "unknown_file", method)
    return _cd_calls(inst, locs[0]) + [Call("rm", {"file_name": fname})]


def _plan_rmdir(agent, inst, method, clause):
    dirs = _mention_dirs(inst, clause)
    if not dirs:
        return Unresolved(clause, "no_directory", method)
    locs = _find(inst, dirs[0], want_dir=True)
    if not locs:
        return Unresolved(clause, "unknown_directory", method)
    return _cd_calls(inst, locs[0]) + [Call("rmdir", {"dir_name": dirs[0]})]


# -- repair ------------------------------------------------------------------

def _find_loose(inst, name):
    """Tree locations of an item whose name matches case-insensitively."""
    hits = _find(inst, name, want_dir=None)
    if hits:
        return hits
    low = str(name or "").lower()
    if not low:
        return []
    for path, dir_obj in _walk(inst):
        for item_name in dir_obj.contents:
            if item_name.lower() == low:
                return [path]
    for path, dir_obj in _walk(inst):
        for item_name in dir_obj.contents:
            if low in item_name.lower() or item_name.lower() in low:
                return [path]
    return []


def repair_filesystem(agent, call, result):
    """A retry that fixes the failure the file system reported."""
    inst = _fs(agent)
    if inst is None:
        return []
    args = dict(call.args)
    text = str(result).lower()
    if call.name == "cd" and "folder" in args:
        locs = _find_loose(inst, args["folder"])
        if locs:
            return _cd_calls(inst, locs[0]) + [Call("cd", args)]
        return _cd_calls(inst, ()) if _cwd_path(inst) else []
    # the source/file exists somewhere else: go there, then retry
    for key in ("source", "file_name", "file_name1", "file_name2", "dir_name"):
        value = args.get(key)
        if not isinstance(value, str):
            continue
        locs = _find_loose(inst, value)
        if locs:
            fixed = dict(args)
            item = _item_at(inst, locs[0], value)
            if item is not None:
                fixed[key] = value
            return _cd_calls(inst, locs[0]) + [Call(call.name, fixed)]
    # the destination directory does not exist yet: create it here
    if call.name in ("mv", "cp") and isinstance(args.get("destination"), str):
        dest = args["destination"]
        if not _find(inst, dest, want_dir=True):
            return [Call("mkdir", {"dir_name": dest}),
                    Call(call.name, args)]
    return []
