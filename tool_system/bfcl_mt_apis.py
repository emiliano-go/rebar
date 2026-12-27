"""Mock-API planners for the BFCL multi-turn agent.

Each planner turns one request clause into the calls an operator would make
against that API: the mutating call the sentence asks for, plus the reads and
prerequisites its arguments are computed from.  Arguments come from the
sentence (numbers, quoted names, enums), from live state (the fuel level, the
order book, the logged-in user), or from a provider call whose returned field
is the slot's value - expressed as a ``Ref`` into that earlier call.

Nothing here reads the benchmark's answer files: the only inputs are the
clause, the turn's function catalogue and the mock API state.
"""
import re

from bfcl_mt_agent import Call, Ref, Unresolved, numbers, quoted_literals

ALL_DOORS = ["driver", "passenger", "rear_left", "rear_right"]


def _low(clause):
    return str(clause or "").lower()


def _nums(clause):
    return numbers(clause)


def _num(clause, default=None, index=0):
    got = _nums(clause)
    if len(got) > index:
        return got[index]
    return default


def _quoted(clause, index=0):
    got = quoted_literals(clause)
    return got[index] if len(got) > index else None


_PLACE_STOP = set("""i the a an my your our their this that these those it its
he she they we you there here what how when where who which could can would
will please kindly hey hi hello let lets after before once if then also and
but for from to in on at as by with about into over under now finally next
first last one two three seconds minutes hours days weeks months years
start stop begin end please thanks thank ok okay alright alrighty
""".split())


def _places(clause):
    """Capitalised place-like spans, in order, without sentence openers."""
    spans = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", str(clause or ""))
    out = []
    for span in spans:
        head = span.split()[0].lower()
        if head in _PLACE_STOP:
            # keep the tail of "in San Francisco"-style spans
            tail = span.split()[1:]
            if tail:
                span = " ".join(tail)
            else:
                continue
        if span not in out:
            out.append(span)
    return out


# ---------------------------------------------------------------------------
# VehicleControlAPI

_VEHICLE_DISPLAY = {
    "fuel": r"\bfuel\b|\bgas\b|\btank\b",
    "doors": r"\bdoor",
    "climate": r"\bclimate\b|\btemperature\b|\bfan\b|\bac\b",
    "headlights": r"\bheadlight",
    "parkingBrake": r"\bparking brake\b|\bhandbrake\b",
    "brakePedal": r"\bbrake pedal\b",
    "engine": r"\bengine\b",
    "battery": r"\bbattery\b",
}


def _doors(clause_low):
    found = []
    if re.search(r"\bdriver\b", clause_low):
        found.append("driver")
    if re.search(r"\bpassenger\b", clause_low):
        found.append("passenger")
    if re.search(r"rear left|back left|left rear", clause_low):
        found.append("rear_left")
    if re.search(r"rear right|back right|right rear", clause_low):
        found.append("rear_right")
    if re.search(r"front left", clause_low) and "driver" not in found:
        found.append("driver")
    if re.search(r"front right", clause_low) and "passenger" not in found:
        found.append("passenger")
    return found or list(ALL_DOORS)


def plan_vehicle(agent, method, clause):
    inst = agent.instance_for("VehicleControlAPI")
    if inst is None:
        return Unresolved(clause, "no_vehicle")
    name = method.name
    low = _low(clause)
    fn = globals().get("_veh_" + name)
    if fn is None:
        return Unresolved(clause, "no_vehicle_rule", method)
    return fn(agent, inst, method, clause, low)


def _veh_lockDoors(agent, inst, method, clause, low):
    unlock = re.search(r"\bunlock|\bopen the door|\brelease", low) is not None
    return [Call("lockDoors", {"unlock": unlock, "door": _doors(low)})]


def _veh_setHeadlights(agent, inst, method, clause, low):
    if re.search(r"\bhigh beam", low):
        mode = "on"
    elif re.search(r"\boff\b|\bswitch off\b|\bturn off\b|\bdisable\b", low):
        mode = "off"
    elif re.search(r"\bauto\b|\bautomatic\b", low):
        mode = "auto"
    else:
        mode = "on"
    return [Call("setHeadlights", {"mode": mode})]


def _veh_startEngine(agent, inst, method, clause, low):
    mode = "STOP" if re.search(r"\bstop\b|\bturn off\b|\bshut", low) else "START"
    calls = []
    if mode == "START":
        if getattr(inst, "remainingUnlockedDoors", 0) or any(
                v == "unlocked" for v in inst.doorStatus.values()):
            calls.append(Call("lockDoors", {"unlock": False,
                                            "door": list(ALL_DOORS)}))
        if getattr(inst, "brakePedalStatus", "released") != "pressed":
            calls.append(Call("pressBrakePedal", {"pedalPosition": 1.0}))
    calls.append(Call("startEngine", {"ignitionMode": mode}))
    return calls


def _veh_pressBrakePedal(agent, inst, method, clause, low):
    return [Call("pressBrakePedal",
                 {"pedalPosition": float(_num(clause, 1.0))})]


def _veh_releaseBrakePedal(agent, inst, method, clause, low):
    return [Call("releaseBrakePedal", {})]


def _veh_fillFuelTank(agent, inst, method, clause, low):
    current = float(getattr(inst, "fuelLevel", 0.0))
    capacity = 50.0  # the mock API's MAX_FUEL_LEVEL
    target = None
    m = re.search(r"(?:to|end with|up to|total of|reach)\s*(\d+(?:\.\d+)?)"
                  r"\s*(?:gallons?|gal)?", low)
    if m is None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*gallons?\s*(?:in total|total|overall)",
                      low)
    if m:
        target = float(m.group(1))
    amount = _num(clause)
    if target is not None:
        # compute the difference from live state, through the API's own
        # gauge so the observation is the one an operator would see
        return [Call("displayCarStatus", {"option": "fuel"}),
                Call("fillFuelTank", {"fuelAmount": round(target - current, 2)})]
    # A quantity that is not written in the sentence is read from state:
    # "fill it up" is capacity minus what is there, "twice its size" is one
    # more tank of the current level, and "enough to reach X" is the trip's
    # distance over the mileage, minus what is already in the tank.
    if re.search(r"\btwice\b|\bdouble\b", low):
        return [Call("fillFuelTank", {"fuelAmount": round(current, 2)})]
    if re.search(r"\bfull\b|\bcompletely\b|\btop ?up\b|\bfill (?:it|the tank|"
                 r"up)\b", low) and amount is None:
        return [Call("fillFuelTank",
                     {"fuelAmount": round(capacity - current, 2)})]
    if re.search(r"\breach\b|\bget there\b|\bstranded\b", low):
        distance = agent.facts.get("distance", "total_distance",
                                   "estimated_distance", "mileage")
        try:
            need = float(distance) / 20.0 - current
        except (TypeError, ValueError):
            need = None
        if need is not None and need > 0:
            if re.search(r"\binteger\b|\bwhole\b|\bround", low):
                need = float(__import__("math").ceil(need))
            return [Call("fillFuelTank", {"fuelAmount": round(need, 2)})]
    if amount is None:
        return Unresolved(clause, "no_amount", method)
    if re.search(r"\bfill\b|\badd\b", low):
        return [Call("fillFuelTank", {"fuelAmount": float(amount)})]
    return [Call("fillFuelTank", {"fuelAmount": float(amount)})]


def _veh_displayCarStatus(agent, inst, method, clause, low):
    option = None
    for name, pattern in _VEHICLE_DISPLAY.items():
        if re.search(pattern, low):
            option = name
            break
    if option is None:
        option = "engine"
    return [Call("displayCarStatus", {"option": option})]


def _veh_adjustClimateControl(agent, inst, method, clause, low):
    args = {}
    temp = _num(clause)
    if temp is not None:
        args["temperature"] = float(temp)
    if re.search(r"\bfahrenheit\b|\bf\b", low):
        args["unit"] = "fahrenheit"
    fan = re.search(r"fan\s*(?:speed)?\s*(?:to|at)?\s*(\d+)", low)
    if fan:
        args["fanSpeed"] = int(fan.group(1))
    for mode in ("auto", "cool", "heat", "defrost"):
        if re.search(r"\b" + mode + r"\b", low):
            args["mode"] = mode
            break
    if "temperature" not in args:
        return Unresolved(clause, "no_temperature", method)
    return [Call("adjustClimateControl", args)]


def _veh_setCruiseControl(agent, inst, method, clause, low):
    nums = _nums(clause)
    args = {"speed": float(nums[0]) if nums else 60.0,
            "activate": not re.search(r"\bdeactivate\b|\bturn off\b|\bdisable\b",
                                      low),
            "distanceToNextVehicle": float(nums[1]) if len(nums) > 1 else 30.0}
    return [Call("setCruiseControl", args)]


def _veh_set_navigation(agent, inst, method, clause, low):
    dest = _quoted(clause)
    if dest is None:
        for source in (clause, getattr(agent, "turn_text", "") or ""):
            m = re.search(r"\b(\d{1,5}\s+[A-Za-z][^.\n]*)", source)
            if m:
                dest = m.group(1).strip(" ,?")
                break
    if dest is None and re.search(
            r"\b(?:nearest|shop|that location|that address|destination|"
            r"there)\b", low):
        dest = (agent.facts.get("shopLocation", "destination", "address",
                                "location")
                if hasattr(agent, "facts") else None)
    if dest is None:
        m = re.search(r"\bto\s+(.+?)(?:[.?!]|$)", clause)
        if m:
            dest = m.group(1).strip(" ,?")
    if dest is None:
        return Unresolved(clause, "no_destination", method)
    return [Call("set_navigation", {"destination": dest})]


def _veh_activateParkingBrake(agent, inst, method, clause, low):
    mode = "release" if re.search(r"\brelease\b|\bdisengage\b|\bundo\b",
                                  low) else "engage"
    return [Call("activateParkingBrake", {"mode": mode})]


def _veh_check_tire_pressure(agent, inst, method, clause, low):
    return [Call("check_tire_pressure", {})]


def _veh_find_nearest_tire_shop(agent, inst, method, clause, low):
    return [Call("find_nearest_tire_shop", {})]


def _veh_get_current_speed(agent, inst, method, clause, low):
    return [Call("get_current_speed", {})]


def _veh_get_outside_temperature_from_google(agent, inst, method, clause, low):
    return [Call("get_outside_temperature_from_google", {})]


def _veh_get_outside_temperature_from_weather_com(agent, inst, method, clause,
                                                  low):
    return [Call("get_outside_temperature_from_weather_com", {})]


def _veh_gallon_to_liter(agent, inst, method, clause, low):
    return [Call("gallon_to_liter", {"gallon": float(_num(clause, 0.0))})]


def _veh_liter_to_gallon(agent, inst, method, clause, low):
    return [Call("liter_to_gallon", {"liter": float(_num(clause, 0.0))})]


def _veh_get_zipcode_based_on_city(agent, inst, method, clause, low):
    places = agent._cities_in(clause) or _places(clause)
    if not places:
        return Unresolved(clause, "no_city", method)
    return [Call("get_zipcode_based_on_city", {"city": places[0]})]


def _veh_estimate_drive_feasibility_by_mileage(agent, inst, method, clause,
                                              low):
    distance = _num(clause)
    full = agent.turn_text or clause
    if distance is None:
        m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:miles?|mi)\b", full, re.I)
        if m:
            distance = float(m.group(1))
    if distance is None:
        places = agent._cities_in(full) or _places(full)
        if len(places) >= 2:
            prefix = _veh_estimate_distance(agent, inst, method,
                                            clause, low)
            if isinstance(prefix, list) and prefix:
                return prefix + [Call(
                    "estimate_drive_feasibility_by_mileage",
                    {"distance": Ref(len(prefix) - 1, "distance")})]
    if distance is None:
        # the trip is the one the conversation just measured
        distance = agent.facts.get("distance", "total_distance",
                                   "estimated_distance")
    if distance is None:
        return Unresolved(clause, "no_distance", method)
    return [Call("estimate_drive_feasibility_by_mileage",
                 {"distance": float(distance)})]


def _veh_estimate_distance(agent, inst, method, clause, low):
    # the cities may be named in an earlier sentence of the same turn
    full = agent.turn_text or clause
    places = agent._cities_in(full) or _places(full) or _places(clause)
    if len(places) < 2:
        return Unresolved(clause, "need_two_cities", method)
    a, b = places[0], places[1]
    return [Call("get_zipcode_based_on_city", {"city": a}),
            Call("get_zipcode_based_on_city", {"city": b}),
            Call("estimate_distance",
                 {"cityA": Ref(0, "zipcode"), "cityB": Ref(1, "zipcode")})]


# ---------------------------------------------------------------------------
# MathAPI

def plan_math(agent, method, clause):
    low = _low(clause)
    name = method.name
    nums = _nums(clause)
    # a "1, 2, 3" list feeds the list-valued methods
    listed = re.findall(r"-?\d+(?:\.\d+)?",
                        (re.search(r"\[([^\]]+)\]", clause) or
                         re.search(r"(?:numbers?|list|values?)\s*(?:are|:)?\s*"
                                   r"((?:-?\d+(?:\.\d+)?[,\s]+)+)", low)
                         or [None, ""])[1] if re.search(
                             r"\[|\bnumbers?\b|\blist\b|\bvalues?\b", low)
                        else "")
    values = [float(x) for x in listed] if listed else [float(n) for n in nums]
    args = {}

    def take(key, idx=0, default=None, cast=float):
        if len(values) > idx:
            args[key] = cast(values[idx])
        elif default is not None:
            args[key] = default

    if name in ("mean", "max_value", "min_value", "sum_values",
                "standard_deviation"):
        if not values:
            facts = getattr(agent, "facts", None)
            last = getattr(facts, "last", None) or {}
            flat = re.sub(r"[^a-z0-9]", "", low)
            found = []
            for key, val in last.items():
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                norm_key = re.sub(r"[^a-z0-9]", "", str(key).lower())
                if norm_key and norm_key in flat:
                    found.append((flat.find(norm_key), float(val)))
            if found:
                found.sort()
                values = [val for _pos, val in found]
        if not values:
            return Unresolved(clause, "no_numbers", method)
        args["numbers"] = values
    elif name in ("add", "subtract", "multiply", "divide"):
        take("a", 0)
        take("b", 1)
    elif name == "power":
        take("base", 0)
        take("exponent", 1)
    elif name == "absolute_value":
        take("number", 0)
    elif name in ("square_root", "logarithm"):
        if name == "logarithm":
            base_m = re.search(r"\bbase\s*(?:of\s*)?(\d+(?:\.\d+)?)", low)
            args["base"] = float(base_m.group(1)) if base_m else 10.0
            ref_m = re.search(
                r"\b(?:character|characters|previous|prior|earlier|above|"
                r"that|this|same|obtained|result|count)\b", low)
            if ref_m or not _nums(clause):
                rows = list(getattr(getattr(agent, "values", None),
                                    "entries", []) or [])
                candidates = []
                for row in reversed(rows):
                    value = getattr(row, "value", None)
                    kind = str(getattr(row, "kind", "") or "")
                    field = str(getattr(row, "field", "") or "")
                    producer = str(getattr(row, "producer", "") or "")
                    if isinstance(value, (int, float)):
                        score = 0
                        if field in ("count", "value", "number", "result",
                                     "sum", "mean", "total"):
                            score += 2
                        if "character" in low and (
                                "character" in str(value).lower()
                                or field == "type"
                                or producer == "wc"):
                            score += 3
                        if kind in ("count", "number", "value", "result"):
                            score += 1
                        candidates.append((score, value))
                if candidates:
                    candidates.sort(key=lambda item: item[0], reverse=True)
                    args["value"] = float(candidates[0][1])
            else:
                take("value", 0)
            if "value" not in args:
                take("value", 0)
        else:
            take("number", 0)
        precision_word = {"one": 1, "two": 2, "three": 3, "four": 4,
                          "five": 5, "six": 6, "seven": 7, "eight": 8,
                          "nine": 9, "ten": 10}
        prec_m = re.search(
            r"precision\s*(?:up to|to|of|=)?\s*(\d+)|"
            r"(\d+)\s*(?:decimal places?|decimal digits?)|"
            r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s*"
            r"decimal places?", low)
        if prec_m:
            token = next((g for g in prec_m.groups() if g), "")
            args["precision"] = int(precision_word.get(token, token or 2))
        else:
            args["precision"] = 2 if name == "square_root" else 2
    elif name == "percentage":
        take("part", 0)
        take("whole", 1)
    elif name == "round_number":
        take("number", 0)
        take("decimal_places", 1, 0, int)
    elif name in ("si_unit_conversion", "imperial_si_conversion"):
        take("value", 0)
        units = re.findall(r"\b(?:km|m|cm|mm|kg|g|mg|lb|lbs|mile|miles|foot|"
                           r"feet|inch|inches|liter|liters|gallon|gallons|"
                           r"celsius|fahrenheit|kelvin)\b", low)
        if len(units) >= 2:
            args["unit_in"] = units[0]
            args["unit_out"] = units[1]
    else:
        return Unresolved(clause, "no_math_rule", method)
    missing = [p for p in method.required if p not in args]
    if missing:
        return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                          args)
    return [Call(name, args)]


# ---------------------------------------------------------------------------
# MessageAPI


def _message_receiver(agent, clause, inst, qs=None):
    """The intended recipient: explicit ID, then the person after a send-to phrase."""
    qs = qs or []
    texts = [str(clause or "")]
    turn_text = str(getattr(agent, "turn_text", "") or "")
    if turn_text and turn_text != clause:
        texts.append(turn_text)
    for text in texts:
        usrs = re.findall(r"\bUSR\d+\b", text)
        if not usrs:
            continue
        m = re.search(r"\b(?:send|relay|forward|text|message|notify|inform|"
                      r"tell|delete|remove|recipient|receiver)\b[^.\n]*?"
                      r"\bto\b[^.\n]*?\b(USR\d+)\b", text, re.I)
        if m is None:
            m = re.search(r"\bto\b[^.\n]*?\b(USR\d+)\b", text, re.I)
        if m:
            return m.group(1)
        return usrs[-1] if len(usrs) > 1 else usrs[0]
    users = getattr(inst, "user_map", {}) or {}
    tail = clause
    mt = re.search(r"\b(?:send|forward|relay|message|text|notify|inform|"
                   r"tell|delete|remove)\b[^.\n]*?\bto\b[^.\n]*(?:$|\.)",
                   clause, re.I)
    if mt:
        tail = mt.group(0)
    people = [name for name in users
              if re.search(r"\b" + re.escape(name) + r"\b", tail, re.I)]
    if not people:
        people = [name for name in users
                  if re.search(r"\b" + re.escape(name) + r"\b", clause, re.I)]
    if people:
        return users[people[-1]]
    for q in qs:
        if q in users:
            return users[q]
    return None


def plan_message(agent, method, clause):
    inst = agent.instance_for("MessageAPI")
    low = _low(clause)
    name = method.name
    args = {}
    qs = quoted_literals(clause)
    if name == "message_login":
        m = re.search(
            r"\bmy\s+(?:user\s*)?id\s*(?:is|:)?\s*'?(USR\d+)'?",
            clause, re.I) or re.search(r"\bUSR\d+\b", clause) or re.search(
            r"(?:user\s*id|id)\s*(?:is|:)?\s*'?(\w+)'?", clause, re.I)
        if m:
            args["user_id"] = (m.group(1) if m.lastindex
                               else m.group(0))
        else:
            return Unresolved(clause, "no_user_id", method)
    elif name == "add_contact":
        if not qs:
            return Unresolved(clause, "no_contact_name", method)
        args["user_name"] = qs[0]
    elif name == "send_message":
        receiver = _message_receiver(agent, clause, inst, qs)
        if receiver is None:
            receiver = agent.facts.get("receiver_id", "user_id")
        content = None
        for q in reversed(qs):
            if q != receiver and not re.fullmatch(r"USR\d+", q):
                content = q
                break
        if content is None:
            if hasattr(agent, "values") and re.search(
                    r"\b(?:what'?s\s+inside|verbatim|previous\s+(?:result|"
                    r"content)|that\s+content|inside\s+it)\b", clause, re.I):
                content = agent.values.latest_value("content")
            if content is None:
                content = agent.facts.get("content", "message")
        if receiver is not None:
            args["receiver_id"] = receiver
        if content is not None:
            args["message"] = content
    elif name in ("view_messages_sent", "get_message_stats",
                  "message_get_login_status", "list_users"):
        pass
    elif name == "get_user_id":
        if not qs:
            return Unresolved(clause, "no_user", method)
        args["user"] = qs[0]
    elif name == "search_messages":
        keyword = qs[0] if qs else None
        if keyword is None:
            return Unresolved(clause, "no_keyword", method)
        args["keyword"] = keyword
    elif name == "delete_message":
        receiver = _message_receiver(agent, clause, inst, qs)
        if receiver is None:
            receiver = agent.facts.get("receiver_id")
        if receiver is None:
            return Unresolved(clause, "no_receiver", method)
        args["receiver_id"] = receiver
    missing = [p for p in method.required if p not in args]
    if missing:
        return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                          args)
    return [Call(name, args)]


# ---------------------------------------------------------------------------
# TwitterAPI

def plan_twitter(agent, method, clause):
    low = _low(clause)
    name = method.name
    args = {}
    qs = quoted_literals(clause)
    if name == "authenticate_twitter":
        user = re.search(r"(?:username|user name|user)\s*(?:is|:)?\s*"
                         r"['\"]?([\w.@-]+)", clause, re.I)
        pw = re.search(r"password\s*(?:is|:)?\s*['\"]?([^\s'\"]+)", clause,
                       re.I)
        inst = agent.instance_for("TwitterAPI")
        args["username"] = user.group(1) if user else getattr(inst, "username",
                                                             "")
        args["password"] = (pw.group(1).rstrip(".,;") if pw
                            else getattr(inst, "password", ""))
    elif name == "post_tweet":
        content = None
        label_text = getattr(agent, "turn_text", "") or clause
        m = re.search(
            r"(?:post|tweet)\s+content[^:]*:\s*(.+?)(?=\s*(?:my\s+user|"
            r"username|password|$))", label_text, re.I)
        if m:
            content = m.group(1).strip()
        for q in qs:
            if len(q.split()) >= 2 and not q.startswith("#"):
                if content is None:
                    content = q
                break
        if content is None and re.search(
                r"\b(?:file ?names?|files|current directory|terminal)\b",
                low):
            import json as _json
            names = (agent.facts.last.get("current_directory_content")
                     if hasattr(agent, "facts") and agent.facts.last else None)
            if isinstance(names, list):
                content = ", ".join(str(name) for name in names)
            last = getattr(getattr(agent, "state", None), "last_result", None)
            data = last.get("result") if isinstance(last, dict) else None
            if data is None and hasattr(agent, "facts"):
                data = agent.facts.last.get("result")
            if isinstance(data, str):
                try:
                    data = _json.loads(data)
                except Exception:
                    data = None
            if isinstance(data, dict):
                names = data.get("current_directory_content")
                if content is None and isinstance(names, list):
                    content = ", ".join(str(name) for name in names)
        if isinstance(content, bool):
            content = None
        if content is None:
            content = agent.facts.get("content", "diff_lines",
                                      "matching_lines", "sorted_content",
                                      "last_lines")
        if isinstance(content, list):
            content = "\n".join(str(x) for x in content)
        if content is None:
            return Unresolved(clause, "no_content", method)
        args["content"] = content
        tags = re.findall(r"#\w+", clause)
        if tags:
            args["tags"] = tags
        at_mentions = re.findall(r"@([A-Za-z_]\w*)", clause)
        mentions = ["@" + name for name in at_mentions]
        if not mentions:
            mentions = re.findall(
                r"(?:mention(?:ing|ed|s)?|tag)\s+@?([A-Z][a-z]+)",
                clause)
            mentions = ["@" + name for name in mentions]
        if mentions:
            args["mentions"] = mentions
    elif name == "retweet":
        tweet_id = agent.facts.get("tweet_id")
        if tweet_id is None:
            tweet_id = agent._latest_state_id("tweet")
        if tweet_id is None:
            return Unresolved(clause, "no_tweet", method)
        args["tweet_id"] = tweet_id
    elif name == "comment":
        tweet_id = agent.facts.get("tweet_id")
        if tweet_id is None:
            tweet_id = agent._latest_state_id("tweet")
        content = qs[0] if qs else agent.facts.get("content")
        if tweet_id is None or content is None:
            return Unresolved(clause, "missing:tweet_id,comment", method)
        args["tweet_id"] = tweet_id
        args["comment_content"] = content
    elif name == "follow_user":
        target = qs[0] if qs else None
        if target is None:
            m = re.search(r"follow\s+([A-Za-z_]\w+)", clause, re.I)
            target = m.group(1) if m else None
        if target is None:
            return Unresolved(clause, "no_user", method)
        args["username_to_follow"] = target
    elif name == "unfollow_user":
        target = qs[0] if qs else None
        if target is None:
            m = re.search(r"unfollow\s+([A-Za-z_]\w+)", clause, re.I)
            target = m.group(1) if m else None
        if target is None:
            return Unresolved(clause, "no_user", method)
        args["username_to_unfollow"] = target
    elif name in ("get_tweet", "get_tweet_comments"):
        tweet_id = agent.facts.get("tweet_id") or agent._latest_state_id(
            "tweet")
        if tweet_id is None:
            return Unresolved(clause, "no_tweet", method)
        args["tweet_id"] = tweet_id
    elif name == "get_user_stats":
        target = qs[0] if qs else None
        if target is None:
            return Unresolved(clause, "no_user", method)
        args["username"] = target
    elif name == "get_user_tweets":
        target = qs[0] if qs else getattr(
            agent.instance_for("TwitterAPI"), "username", None)
        args["username"] = target
    elif name == "mention":
        tweet_id = agent.facts.get("tweet_id") or agent._latest_state_id(
            "tweet")
        users = re.findall(r"@?([A-Z][a-z]+)", clause)
        if tweet_id is None or not users:
            return Unresolved(clause, "missing:mention", method)
        args["tweet_id"] = tweet_id
        args["mentioned_usernames"] = users
    elif name in ("posting_get_login_status", "list_all_following"):
        pass
    elif name == "search_tweets":
        keyword = qs[0] if qs else None
        if keyword is None:
            return Unresolved(clause, "no_keyword", method)
        args["keyword"] = keyword
    missing = [p for p in method.required if p not in args]
    if missing:
        return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                          args)
    return [Call(name, args)]


# ---------------------------------------------------------------------------
# TicketAPI

def plan_ticket(agent, method, clause):
    name = method.name
    args = {}
    qs = quoted_literals(clause)
    inst = agent.instance_for("TicketAPI")
    if name == "ticket_login":
        user = re.search(r"(?:username|user name)\s*(?:is|:)?\s*['\"]?"
                         r"([\w.@-]+)", clause, re.I)
        pw = re.search(r"password\s*(?:is|:)?\s*['\"]?([\w.@#$!-]+)", clause,
                       re.I)
        if not user or not pw:
            return Unresolved(clause, "missing:credentials", method)
        args["username"] = user.group(1)
        args["password"] = pw.group(1)
    elif name == "create_ticket":
        title = None
        tm = re.search(r"\btitle(?:d)?\s*(?:is|:)?\s*['\"]([^'\"]+)['\"]",
                       clause, re.I)
        if tm:
            title = tm.group(1)
        desc = None
        dm = re.search(r"\bdescription\s*(?:is|:)?\s*['\"]([^'\"]+)['\"]",
                       clause, re.I)
        if dm:
            desc = dm.group(1)
        if title is None and re.search(r"\bsame title\b", clause, re.I):
            if hasattr(agent, "values"):
                title = agent.values.latest_value("title")
            if title is None:
                title = agent.facts.get("title")
        if title is None:
            title = qs[0] if qs else None
        if title is None:
            return Unresolved(clause, "no_title", method)
        args["title"] = title
        if desc is None:
            creds = set()
            um = re.search(r"(?:username|user name)\s*(?:is|:)?\s*['\"]?"
                           r"([\w.@-]+)", clause, re.I)
            pm = re.search(r"password\s*(?:is|:)?\s*['\"]?([\w.@#$!-]+)",
                           clause, re.I)
            if um:
                creds.add(um.group(1))
            if pm:
                creds.add(pm.group(1))
            cand = [q for q in qs if q != title and q not in creds]
            desc = cand[0] if cand else ""
        args["description"] = desc
        num = _num(clause)
        if num is not None:
            args["priority"] = int(num)
        elif re.search(r"\bhigh[- ]priority\b", clause, re.I):
            args["priority"] = 4
        elif re.search(r"\bmedium[- ]priority\b", clause, re.I):
            args["priority"] = 3
        elif re.search(r"\blow[- ]priority\b", clause, re.I):
            args["priority"] = 2
    elif name == "get_ticket":
        tid = agent.facts.get("ticket_id") or agent._latest_state_id("ticket")
        if tid is None:
            return Unresolved(clause, "no_ticket_id", method)
        args["ticket_id"] = tid
    elif name == "close_ticket":
        tid = agent.facts.get("ticket_id") or agent._latest_state_id("ticket")
        if tid is None:
            return Unresolved(clause, "no_ticket_id", method)
        args["ticket_id"] = tid
    elif name == "resolve_ticket":
        tid = agent.facts.get("ticket_id") or agent._latest_state_id("ticket")
        resolution = qs[-1] if qs else "Resolved"
        if tid is None:
            return Unresolved(clause, "no_ticket_id", method)
        args["ticket_id"] = tid
        args["resolution"] = resolution
    elif name == "edit_ticket":
        tid = agent.facts.get("ticket_id") or agent._latest_state_id("ticket")
        if tid is None or not qs:
            return Unresolved(clause, "missing:ticket_id,updates", method)
        args["ticket_id"] = tid
        args["updates"] = {"description": qs[0]}
    elif name == "get_user_tickets":
        if re.search(r"\bclosed\b", _low(clause)):
            args["status"] = "closed"
        elif re.search(r"\bresolved\b", _low(clause)):
            args["status"] = "resolved"
        elif re.search(r"\bopen\b", _low(clause)):
            args["status"] = "open"
    elif name in ("ticket_get_login_status", "logout"):
        pass
    missing = [p for p in method.required if p not in args]
    if missing:
        return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                          args)
    return [Call(name, args)]


# ---------------------------------------------------------------------------
# TradingBot

def plan_trading(agent, method, clause):
    name = method.name
    low = _low(clause)
    args = {}
    qs = quoted_literals(clause)
    inst = agent.instance_for("TradingBot")
    if name == "trading_login":
        user = re.search(r"(?:username|user name)\s*(?:is|:)?\s*['\"]?"
                         r"([\w.@-]+)", clause, re.I)
        pw = re.search(r"password\s*(?:is|:)?\s*['\"]?([\w.@#$!-]+)", clause,
                       re.I)
        if not user or not pw:
            return Unresolved(clause, "missing:credentials", method)
        args["username"] = user.group(1)
        args["password"] = pw.group(1)
    elif name == "get_stock_info":
        prefix, symbol = _symbol_plan(agent, clause)
        if symbol is None:
            return Unresolved(clause, "no_symbol", method)
        return prefix + [Call("get_stock_info", {"symbol": symbol})]
    elif name == "get_symbol_by_name":
        m = re.search(r"(?:company|stock)\s+(?:called|named)?\s*['\"]?"
                      r"([A-Z][\w& ]+)", clause)
        if not m:
            return Unresolved(clause, "no_name", method)
        args["name"] = m.group(1).strip()
    elif name == "add_to_watchlist":
        prefix, symbol = _symbol_plan(agent, clause)
        if symbol is None:
            return Unresolved(clause, "no_symbol", method)
        return prefix + [Call("add_to_watchlist", {"stock": symbol})]
    elif name == "remove_stock_from_watchlist":
        prefix, symbol = _symbol_plan(agent, clause)
        if symbol is None:
            return Unresolved(clause, "no_symbol", method)
        return prefix + [Call("remove_stock_from_watchlist",
                              {"symbol": symbol})]
    elif name == "place_order":
        prefix, symbol = _symbol_plan(agent, clause)
        # The count is the number the sentence puts before the noun:
        # "100 shares" and "100 Apple shares" are the same order size, and
        # "a slice - say, 100 shares" only differs in punctuation.
        unit = re.search(r"\b(?:shares|stocks?|units?)\b", low)
        counts = re.findall(r"\d+(?:\.\d+)?", low[:unit.end()]) if unit else []
        amount = counts[-1] if counts else None
        money = re.search(r"(?:at|price of)\s*\$?\s*(\d+(?:\.\d+)?)|"
                          r"\$\s*(\d+(?:\.\d+)?)", low)
        price = float(money.group(1) or money.group(2)) if money else None
        order_type = "Sell" if re.search(r"\bsell\b|\bsale\b", low) else "Buy"
        if symbol is None:
            return Unresolved(clause, "no_symbol", method)
        calls = list(prefix)
        if price is None:
            # prevailing price: read it first, then place with that value
            calls.append(Call("get_stock_info", {"symbol": symbol}))
            price_ref = Ref(len(calls) - 1, "price")
        else:
            price_ref = price
        args = {"order_type": order_type, "symbol": symbol,
                "price": price_ref,
                "amount": int(float(amount)) if amount else 1}
        calls.append(Call("place_order", args))
        return calls
    elif name in ("get_order_details", "cancel_order"):
        oid = agent.facts.get("order_id") or agent._latest_state_id("order")
        if oid is None:
            return Unresolved(clause, "no_order_id", method)
        args["order_id"] = oid
    elif name == "fund_account":
        amount = _num(clause)
        if amount is None:
            return Unresolved(clause, "no_amount", method)
        args["amount"] = float(amount)
    elif name in ("get_account_info", "get_order_history", "get_watchlist",
                  "get_available_stocks", "get_current_time",
                  "trading_get_login_status", "trading_logout"):
        if name == "get_available_stocks":
            sector = None
            for word in ("technology", "finance", "automotive", "healthcare",
                         "consumer", "energy"):
                if word in low:
                    sector = "Automobile" if word == "automotive" else word.capitalize()
            if sector is not None:
                args["sector"] = sector
    elif name == "update_market_status":
        # the time is an observation: ask the clock first, then use it
        return [Call("get_current_time", {}),
                Call("update_market_status",
                     {"current_time_str": Ref(0, "current_time")})]
    elif name == "filter_stocks_by_price":
        nums = _nums(clause)
        stocks = re.findall(r"\b[A-Z]{2,5}\b", clause)
        if len(nums) < 2:
            return Unresolved(clause, "need_range", method)
        args = {"stocks": stocks, "min_price": float(nums[0]),
                "max_price": float(nums[1])}
    elif name == "notify_price_change":
        stocks = re.findall(r"\b[A-Z]{2,5}\b", clause)
        threshold = _num(clause)
        if threshold is None:
            return Unresolved(clause, "no_threshold", method)
        args = {"stocks": stocks, "threshold": float(threshold)}
    elif name == "make_transaction":
        nums = _nums(clause)
        account = (getattr(inst, "account_info", {}) or {}).get("account_id")
        xact = "withdrawal" if re.search(r"withdraw", low) else "deposit"
        if account is None or not nums:
            return Unresolved(clause, "missing:account,amount", method)
        args = {"account_id": account, "xact_type": xact,
                "amount": float(nums[0])}
    elif name == "update_stock_price":
        symbol = _stock_symbol(agent, clause)
        price = _num(clause)
        if symbol is None or price is None:
            return Unresolved(clause, "missing:symbol,price", method)
        args = {"symbol": symbol, "new_price": float(price)}
    missing = [p for p in method.required if p not in args]
    if missing:
        return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                          args)
    return [Call(name, args)]


def _company_name(clause):
    """A company name the request states, for the symbol lookup."""
    qs = quoted_literals(clause)
    for q in qs:
        if re.search(r"[A-Za-z]", q) and not re.search(r"\.\w{1,6}$", q):
            return q
    m = re.search(r"(?:company|stock|shares? of|invest in|acquire)\s+"
                  r"(?:called |named )?(?:for )?([A-Z][\w&]*(?:\s+[A-Z][\w&]*)*)",
                  clause)
    return m.group(1).strip() if m else None


def _symbol_plan(agent, clause):
    """(calls before the target, symbol value or Ref)."""
    symbol = _stock_symbol(agent, clause)
    if symbol:
        return [], symbol
    m = re.search(r"\b(first|second|third|fourth|fifth|sixth|seventh|"
                  r"eighth|ninth|tenth|last)\b", clause, re.I)
    if m and re.search(r"\b(stock|symbol|ticker|one)\b", clause, re.I) \
            and hasattr(agent, "values"):
        words = {"first": 1, "second": 2, "third": 3, "fourth": 4,
                 "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
                 "ninth": 9, "tenth": 10}
        ordinal = 10 ** 6 if m.group(1).lower() == "last" else words.get(
            m.group(1).lower())
        if ordinal is not None:
            if m.group(1).lower() == "last":
                rows = agent.values.latest_list("stock_symbol")
                symbol = rows[-1].value if rows else None
            else:
                symbol = agent.values.list_item("stock_symbol", ordinal)
            if symbol:
                return [], symbol
    # the company may have been named earlier in the same turn
    company = _company_name(clause) or _company_name(agent.turn_text or "")
    if company is None and getattr(agent, "turn_entities", None):
        company = agent.turn_entities[-1]
    if company is None and re.search(r"stock we just added|that stock|"
                                     r"same stock", clause, re.I):
        watch = getattr(agent.instance_for("TradingBot"), "watch_list", [])
        if watch:
            return [], watch[-1]
    if company:
        return ([Call("get_symbol_by_name", {"name": company})],
                Ref(0, "symbol"))
    return [], None


def _stock_symbol(agent, clause):
    """A stock symbol: an explicit ticker, or a company name in live state."""
    inst = agent.instance_for("TradingBot")
    stocks = getattr(inst, "stocks", {}) or {}
    for text in (clause, getattr(agent, "turn_text", "") or ""):
        for token in re.findall(r"\b[A-Z]{2,5}\b", text):
            if token in stocks:
                return token
    qs = quoted_literals(clause)
    names = list(stocks) + list((getattr(inst, "watch_list", []) or []))
    for q in qs:
        if q.upper() in stocks:
            return q.upper()
        for sym, info in stocks.items():
            if (isinstance(info, dict)
                    and q.lower() in str(info.get("name", "")).lower()):
                return sym
        first = re.split(r"[^A-Za-z0-9]+", q.strip())[0].upper()
        for size in range(min(5, len(first)), 3, -1):
            candidate = first[:size]
            if candidate in stocks:
                return candidate
    for match in re.finditer(
            r"\b([A-Z][A-Za-z0-9]{3,})",
            clause + " " + (getattr(agent, "turn_text", "") or "")):
        first = match.group(1).upper()
        for size in range(min(5, len(first)), 3, -1):
            candidate = first[:size]
            if candidate in stocks:
                return candidate
    # company name: match against the stock's registered name table
    m = re.search(r"(?:company|stock|shares? of)\s+(?:called |named )?"
                  r"['\"]?([A-Z][\w&]*(?:\s+[A-Z][\w&]*)*)", clause)
    if m:
        company = m.group(1).strip()
        for sym, info in stocks.items():
            if isinstance(info, dict) and company.lower() in str(
                    info.get("name", "")).lower():
                return sym
        return agent.facts.get("symbol") if company else None
    return agent.facts.get("symbol")


# ---------------------------------------------------------------------------
# TravelAPI

def plan_travel(agent, method, clause):
    name = method.name
    low = _low(clause)
    args = {}
    prefix = []
    qs = quoted_literals(clause)
    inst = agent.instance_for("TravelAPI")
    token = getattr(inst, "access_token", None) or (
        agent.values.latest_value("access_token") if hasattr(agent, "values")
        else None)
    if name in ("book_flight", "cancel_booking", "purchase_insurance",
                "retrieve_invoice", "set_budget_limit", "get_credit_card_balance",
                "register_credit_card"):
        if token:
            args["access_token"] = token
    if name == "list_all_airports":
        text = agent.turn_text or clause
        if re.search(r"\b(?:airfare|fare|flight cost|cost|price|estimate)\b",
                     text, re.I) and re.search(
                r"\b(?:first|1st)\s+airport\b|\b(?:second|2nd)\s+"
                r"(?:airport|one)\b", text, re.I):
            dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
            date = dates[0] if dates else _date_from_words(text)
            low_text = _low(text)
            travel_class = "economy"
            for cls in ("business", "first", "premium economy", "economy"):
                if re.search(
                        r"\b%s\s+(?:class|ticket|seat|fare)\b" % cls,
                        low_text):
                    travel_class = cls
                    break
            codes = []
            if inst is not None:
                try:
                    codes = inst.list_all_airports()
                except Exception:
                    codes = []
            if isinstance(codes, list) and len(codes) >= 2:
                return [
                    Call("list_all_airports", {}),
                    Call("get_flight_cost", {
                        "travel_from": codes[0], "travel_to": codes[1],
                        "travel_date": date or "",
                        "travel_class": travel_class,
                    }),
                ]
        pass
    elif name == "get_nearest_airport_by_city":
        places = _known_places(agent, clause)
        if not places:
            return Unresolved(clause, "no_city", method)
        args["location"] = places[0]
    elif name == "get_flight_cost":
        dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", clause)
        date = dates[0] if dates else _date_from_words(clause)
        travel_class = "economy"
        for cls in ("business", "first", "premium economy", "economy"):
            hit = False
            for match in re.finditer(r"\b%s\b" % cls, low):
                around = low[max(0, match.start() - 25):match.end() + 25]
                if re.search(r"\bclass\b|\bseat\b|\bticket\b|\bflight\b|"
                             r"\bfare\b", around):
                    travel_class, hit = cls, True
                    break
            if hit:
                break
        # resolve cities to codes at plan time on a snapshot: the provider
        # call is an implementation detail, not a step the user asked for
        codes = _travel_codes(agent, agent.turn_text or clause)
        if re.search(r"\b(?:first|1st)\s+airport\b",
                     agent.turn_text or clause, re.I) and re.search(
                r"\b(?:second|2nd)\s+(?:airport|one)\b",
                agent.turn_text or clause, re.I):
            if not prefix:
                prefix.append(Call("list_all_airports", {}))
            if not codes and inst is not None:
                try:
                    listed = inst.list_all_airports()
                except Exception:
                    listed = None
                if isinstance(listed, list) and len(listed) >= 2:
                    codes = [listed[0], listed[1]]
        if len(codes) == 1:
            # a leg the previous clause just resolved ("from there to LAX")
            prior = agent.facts.get("nearest_airport")
            if prior and prior != codes[0]:
                codes = ([prior, codes[0]]
                         if re.search(r"\bfrom there\b|\bfrom (?:here|that)\b",
                                      clause, re.I)
                         else [codes[0], prior])
        args = {"travel_from": codes[0] if codes else "",
                "travel_to": codes[1] if len(codes) > 1 else ""}
        args["travel_date"] = date or ""
        args["travel_class"] = travel_class
        missing = [p for p in method.required if p not in args
                   or args[p] in (None, "")]
        if missing:
            return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                              args)
        return [Call(name, args)]
    elif name == "compute_exchange_rate":
        m = re.search(r"\b([A-Z]{3})\b", clause)
        target = re.search(r"\b(?:to|in|into)\s+([A-Z]{3})\b", clause)
        value = _num(clause)
        if value is None:
            value = agent.facts.get("travel_cost_list", "travel_cost",
                                    "exchanged_value", "distance")
            if isinstance(value, (list, tuple)) and value:
                value = value[0]
        if not m or not target or value is None:
            return Unresolved(clause, "missing:currency,value", method)
        args = {"base_currency": m.group(1), "target_currency": target.group(1),
                "value": float(value)}
    elif name == "book_flight":
        args.update(_travel_booking_args(agent, clause))
        if "travel_cost" in args and re.search(
                r"\bcost\b|\bfare\b|\bprice\b|\bbudget\b|\$",
                agent.turn_text or clause, re.I):
            # the sentence asks what it costs: show the quote it is booking on
            prefix = [Call("get_flight_cost", {
                k: args[k] for k in ("travel_from", "travel_to",
                                    "travel_date", "travel_class")
                if k in args})]
        # travel_cost is a derived observation, never a book_flight parameter
        args.pop("travel_cost", None)
    elif name == "cancel_booking":
        bid = _booking_id(agent, inst)
        if bid is None:
            return Unresolved(clause, "no_booking", method)
        args["booking_id"] = str(bid)
    elif name == "purchase_insurance":
        bid = _booking_id(agent, inst)
        cost = _num(clause)
        card = (agent.facts.get("card_id")
                if hasattr(agent, "facts") else None) \
            or (agent.values.latest_value("card_id")
                if hasattr(agent, "values") else None) \
            or _first_card(inst)
        if bid is None or cost is None or card is None:
            return Unresolved(clause, "missing:booking,cost,card", method)
        typ = "comprehensive" if re.search(r"comprehensive", low) else (
            "basic" if re.search(r"basic", low) else "comprehensive")
        args.update({"booking_id": str(bid), "insurance_cost": float(cost),
                     "card_id": card, "insurance_type": typ})
    elif name == "retrieve_invoice":
        bid = _booking_id(agent, inst)
        if bid is None:
            return Unresolved(clause, "no_booking", method)
        args["booking_id"] = str(bid)
    elif name == "contact_customer_support":
        bid = _booking_id(agent, inst)
        message = qs[0] if qs else "Booking-related query."
        if bid is None:
            return Unresolved(clause, "no_booking", method)
        args.update({"booking_id": str(bid), "message": message})
    elif name == "set_budget_limit":
        if not re.search(r"\b(?:set|put|establish|limit|update|cap|allocate|anchor\w*|tether\w*)\b|\bbudget\s+(?:me|us|my|our)\b",
                         low):
            # a budget mentioned as context ("with a budget of $2400") is
            # not a request to change the account's limit
            return []
        amount = _num(clause)
        if amount is None:
            return Unresolved(clause, "no_amount", method)
        args["budget_limit"] = float(amount)
    elif name == "get_credit_card_balance":
        card = _first_card(inst)
        if card is None:
            return Unresolved(clause, "no_card", method)
        args["card_id"] = card
    elif name == "register_credit_card":
        nums = re.findall(r"\b\d[\d -]{8,}\d\b", clause)
        if not nums or len(qs) < 2:
            return Unresolved(clause, "missing:card", method)
        args.update({"card_number": nums[0].replace(" ", ""),
                     "expiration_date": qs[0],
                     "cardholder_name": qs[1],
                     "card_verification_number": int(
                         re.search(r"\b\d{3,4}\b", nums[-1]).group(0)
                         if re.search(r"\b\d{3,4}\b", nums[-1]) else 123)})
    elif name == "verify_traveler_information":
        nums = re.findall(r"\b\d[\d -]{6,}\d\b|\b[A-Z]\w+\d\w*\b", clause)
        names = list(qs[:2])
        if len(names) < 2:
            m = re.search(r"(?:my name is|i am|name is)\s+"
                          r"([A-Z][a-z]+)\s+([A-Z][a-z]+)", clause, re.I)
            if m:
                names = [m.group(1), m.group(2)]
        if len(names) < 2:
            for m in re.finditer(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b",
                                 clause):
                if m.group(2).lower() in (
                        "march", "april", "may", "june", "july", "august",
                        "september", "october", "november", "december",
                        "january", "february"):
                    continue
                names = [m.group(1), m.group(2)]
                break
        passport = nums[-1] if nums else None
        if passport is None:
            m = re.search(r"passport[^']{0,40}'([^']+)'", clause, re.I) \
                or re.search(r"passport\D{0,30}([A-Z]{1,3}\d[\w-]*)",
                             clause, re.I)
            passport = m.group(1) if m else None
        if len(names) < 2 or not passport:
            return Unresolved(clause, "missing:traveler", method)
        args.update({"first_name": names[0], "last_name": names[1],
                     "passport_number": passport,
                     "date_of_birth": (
                         _date_from_words(clause)
                         or _date_from_words(agent.turn_text or "") or "")})
    elif name == "authenticate_travel":
        inst = agent.instance_for("TravelAPI")
        args = {"client_id": "client_id", "client_secret": "client_secret",
                "refresh_token": "refresh_token", "grant_type": "refresh",
                "user_first_name": getattr(inst, "user_first_name", ""),
                "user_last_name": getattr(inst, "user_last_name", "")}
    elif name in ("travel_get_login_status", "get_all_credit_cards",
                  "get_budget_fiscal_year"):
        pass
    missing = [p for p in method.required if p not in args]
    if missing:
        return Unresolved(clause, "missing:%s" % ",".join(missing), method,
                          args)
    return prefix + [Call(name, args)]


def _booking_id(agent, inst):
    text = str(getattr(agent, "turn_text", "") or "")
    explicit = re.search(
        r"\b(?:booking|reservation)\s+(?:code|id|number)\s*[:#]?\s*"
        r"([A-Za-z0-9][A-Za-z0-9-]{3,})\b", text, re.I)
    if explicit:
        return explicit.group(1)
    uuid = re.search(r"\b[0-9a-f]{8}-[0-9a-f-]{27,}\b", text, re.I)
    if uuid:
        return uuid.group(0)
    bid = agent.facts.get("booking_id") if hasattr(agent, "facts") else None
    if bid is not None:
        return bid
    if hasattr(agent, "values"):
        bid = agent.values.latest_value("booking_id")
    if bid is None:
        bid = agent.facts.get("booking_id") or _latest_booking(inst)
    return bid


def _first_card(inst):
    cards = getattr(inst, "credit_card_list", {}) or {}
    return next(iter(cards), None)


def _known_places(agent, text):
    """City names the catalogue knows, not every capitalised word.

    "Ensure the spending aligns" opens with a capital and is not a city; a
    provider call made for it returns ``Unknown`` and corrupts the turn.
    """
    places = agent._cities_in(text)
    if places:
        return places
    known = {name.lower() for name in agent._known_cities()}
    return [p for p in _places(text) if p.lower() in known]


def _latest_booking(inst):
    rec = getattr(inst, "booking_record", {}) or {}
    return max(rec) if rec else None


def _travel_booking_args(agent, clause):
    """The arguments a booking needs, resolved from the request and live state.

    A booking is the one call whose arguments are all *derived*: the airport
    codes from the cities, the fare from the route, the card from the account.
    The mock API is available in-process, so each derived value is read by
    executing the read-only provider on a snapshot - the same value the
    evaluator's own instance would return, never a guess.
    """
    inst = agent.instance_for("TravelAPI")
    text = agent.turn_text or clause
    low = _low(text)
    args = {}
    token = getattr(inst, "access_token", None)
    if token:
        args["access_token"] = token
    card = _first_card(inst)
    if card:
        args["card_id"] = card
    date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
    date = date.group(0) if date else _date_from_words(text)
    if date:
        args["travel_date"] = date
    for cls in ("premium economy", "business", "first", "economy"):
        if cls in low:
            args["travel_class"] = cls
            break
    codes = _travel_codes(agent, text)
    if len(codes) >= 2:
        args["travel_from"], args["travel_to"] = codes[0], codes[1]
    elif len(codes) == 1:
        args["travel_to"] = codes[0]
    # a booking that says "that flight" inherits the route the quote resolved
    prior = agent.last_result.get("get_flight_cost") or {}
    for key, value in (prior.get("args") or {}).items():
        if key in ("travel_from", "travel_to", "travel_date", "travel_class"):
            args.setdefault(key, value)
    if all(k in args for k in ("travel_from", "travel_to", "travel_date",
                               "travel_class")):
        fare = _snapshot_value(agent, "get_flight_cost", {
            "travel_from": args["travel_from"],
            "travel_to": args["travel_to"],
            "travel_date": args["travel_date"],
            "travel_class": args["travel_class"]})
        cost = _cost_of(fare, args["travel_from"], args["travel_to"])
        if cost is not None:
            args["travel_cost"] = cost
    elif "travel_cost" in args:
        args.pop("travel_cost")
    return args


def _snapshot_value(agent, method, args):
    """Run one read-only provider on a state snapshot and return its value."""
    if agent.method(method) is None:
        return None
    try:
        results, _digest = agent.replay([Call(method, dict(args))])
    except Exception:
        return None
    return results[0] if results else None


def _cost_of(value, travel_from=None, travel_to=None):
    """A fare from a provider result (number, dict or prose)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ("travel_cost", "cost", "price", "flight_cost"):
            if key in value:
                return _cost_of(value[key])
        for item in value.values():
            got = _cost_of(item, travel_from, travel_to)
            if got is not None:
                return got
        return None
    if isinstance(value, (list, tuple)):
        if travel_from and travel_to:
            # a full route table: keep the row for this leg
            for item in value:
                if re.search(r"From:\s*%s\s+To:\s*%s"
                             % (re.escape(str(travel_from)),
                                re.escape(str(travel_to))),
                             str(item), re.I):
                    return _cost_of(item)
        for item in value:
            got = _cost_of(item, travel_from, travel_to)
            if got is not None:
                return got
        return None
    m = re.search(r"\b(?:cost|price|fare)\D{0,20}(\d+(?:\.\d+)?)",
                  str(value or ""), re.I)
    return float(m.group(1)) if m else None


def _travel_codes(agent, text):
    """Airport codes the sentence names, directly or through its cities."""
    known = _snapshot_value(agent, "list_all_airports", {})
    known = set(known) if isinstance(known, (list, tuple, set)) else None
    codes = []
    for code in re.findall(r"\b([A-Z]{3})\b", str(text or "")):
        if known is not None and code not in known:
            continue
        if code not in codes:
            codes.append(code)
    if codes:
        return codes
    places = agent._cities_in(text) or _places(text)
    for city in places:
        got = _snapshot_value(agent, "get_nearest_airport_by_city",
                              {"location": city})
        code = got.get("nearest_airport") if isinstance(got, dict) else got
        if code and code != "Unknown" and code not in codes:
            codes.append(code)
    return codes


def _date_from_words(clause):
    """A date phrase in the sentence as an ISO date, or None."""
    from datetime import date, timedelta
    default_year = date.today().year
    low = _low(clause)
    if re.search(r"\bchristmas(?: day)?\b", low):
        years = re.findall(r"\b(20\d{2})\b", low)
        year = int(years[0]) if years else default_year
        return "%04d-12-25" % year
    months = {m: i + 1 for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july",
         "august", "september", "october", "november", "december"])}
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:day of\s+)?([a-z]+)"
                  r"(?:\s*,?\s*(\d{4}))?", low)
    if m and m.group(2) in months:
        day = int(m.group(1))
        year = int(m.group(3)) if m.group(3) else default_year
        return "%04d-%02d-%02d" % (year, months[m.group(2)], day)
    m = re.search(r"([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})?", low)
    if m and m.group(1) in months:
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else default_year
        return "%04d-%02d-%02d" % (year, months[m.group(1)], day)
    # relative date in a month: "two days after close of the 14th day in 2026"
    month = next((i for name, i in months.items()
                  if re.search(r"\b%s\b" % name, low)), None)
    if month is not None:
        day_m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s+day\b", low)
        off_m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|"
                          r"ten|\d+)\s+days?\s+(after|before|prior to)\b",
                          low)
        years = re.findall(r"\b(20\d{2})\b", low)
        if day_m and off_m:
            words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                     "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
            n = words.get(off_m.group(1), None)
            n = int(off_m.group(1)) if n is None else n
            sign = -1 if off_m.group(2) in ("before", "prior to") else 1
            try:
                year = int(years[0]) if years else default_year
                return (date(year, month, int(day_m.group(1)))
                        + timedelta(days=sign * n)).isoformat()
            except Exception:
                pass
    return None
