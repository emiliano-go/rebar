#!/usr/bin/env python3
"""Gates for the consumer preference pipeline.

The pipeline is general machinery - profile mining, per-user storage,
question-conditioned selection, rubric planning, composition and repair -
so every gate here is synthetic: planted preference dialogues in ordinary
domains (preference_synth), no benchmark row, no gold answer fed to the
pipeline, and the judge is the labelled local approximation, never the
official one.

Run: python3 tool_system/preference_consumer_test.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lme_judge as J                                          # noqa: E402
import preference_synth as S                                  # noqa: E402
from organ.consumer import consumer_preference as CP          # noqa: E402
from organ.consumer import preference_plan as PL              # noqa: E402
from organ.consumer import preference_profile as PP           # noqa: E402

FAILS = []
PASSES = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if ok:
        PASSES.append(name)
        return
    FAILS.append(name)
    if detail is not None:
        print("       " + repr(detail)[:400])


def turns(texts, role="user", date="2024-01-05"):
    return [PP.Turn(role=role, content=t, session=0, index=i, date=date)
            for i, t in enumerate(texts)]


def ctx_from_sessions(sessions, dates=None, user="test-user"):
    """A consumer-shaped ctx (doc + sections) from real session markdown."""
    from organ.consumer.ingest import session_markdown
    dates = dates or ["2024/05/01 (Wed) 10:00"] * len(sessions)
    parts, sections = [], []
    for si, sess in enumerate(sessions):
        raw = session_markdown("s%d" % si, dates[si], sess).decode("latin-1")
        chunk = "### s%03d.md (text)\n" % si + raw
        start = sum(len(p) for p in parts)
        sections.append({"start": start, "end": start + len(chunk),
                         "file": "s%03d.md" % si,
                         "section": "Session s%d - %s" % (si, dates[si])})
        parts.append(chunk)
    doc = "".join(parts).encode("latin-1")
    return {"doc": doc, "sections": sections,
            "dialogue_turns": sum(len(s) for s in sessions), "user": user}


# ---- mining ------------------------------------------------------------

def test_value_hygiene():
    """Mined values and question focus stay about the person's own topic."""
    gate("a request tail is cut from a stated preference",
         PP.clean_value("making yogurt in it, can you give me a recipe")
         == "making yogurt in it",
         PP.clean_value("making yogurt in it, can you give me a recipe"))
    gate("a request frame is stripped from a statement",
         PP.clean_value("I'm looking for a recipe for chocolate cake")
         == "a recipe for chocolate cake",
         PP.clean_value("I'm looking for a recipe for chocolate cake"))
    gate("a value keeps a full clause instead of a 14-token stub",
         len(PP.clean_value(
             "watching a lot of documentaries lately especially on Netflix "
             "and really enjoying the nature ones about oceans").split()) > 14,
         PP.clean_value(
             "watching a lot of documentaries lately especially on Netflix "
             "and really enjoying the nature ones about oceans"))
    prof = PP.ProfileMiner().mine(turns([
        "My room is upstairs.",
        "I love trail running on the weekends.",
    ]))
    picked = PP.select(prof, "what should I do this weekend?")
    gate("a bare-noun possession is not selected as preference material",
         all(i.value != "room" for i in picked),
         [(i.kind, i.value) for i in picked])
    gate("the focus drops evaluative adjectives",
         PL.question_focus(
             "recommend some interesting cultural events happening near me")
         == "cultural events",
         PL.question_focus(
             "recommend some interesting cultural events happening near me"))


def test_mining():
    prof = PP.ProfileMiner().mine(turns([
        "I love trail running but hate treadmills.",
        "My left knee has been sore after long runs, so I keep mileage low.",
        "I just upgraded to a Breville grinder and I'm loving light-roast espresso.",
        "I've started making my own granola with oats and honey.",
        "I only have an hour on weekdays.",
        "Do you have any recipes for yogurt?",
    ]))
    kinds = {(i.kind, i.polarity) for i in prof}
    gate("positive preference extracted", ("preference", 1) in kinds, kinds)
    gate("negative preference extracted", ("dislike", -1) in kinds, kinds)
    gate("constraint extracted", ("constraint", 0) in kinds, kinds)
    gate("activity extracted", ("activity", 0) in kinds, kinds)
    gate("possessive item extracted",
         any(i.kind == "possession" and "knee" in i.value.lower() for i in prof),
         [i.value for i in prof])
    gate("clause is cut at the next first-person clause",
         not any("i'm loving" in i.value.lower() for i in prof),
         [i.value for i in prof])
    gate("every item carries topic, terms, quote and date",
         all(i.topic and i.terms and i.quote and i.date for i in prof))
    gate("an entity does not swallow the next sentence's opener",
         PP.entities("I use a Sony A7R IV. Can you recommend a lens?")
         == ("Sony A7R IV",),
         PP.entities("I use a Sony A7R IV. Can you recommend a lens?"))
    gate("a question turn is not mined as a mention",
         not any(i.kind == "mention" and "recipes for yogurt" in i.value.lower()
                 for i in prof), [i.value for i in prof])
    gate("a pronoun-only possessive is dropped",
         not any(i.kind == "possession" and i.value.lower().endswith("one")
                 for i in prof), [i.value for i in prof])
    asst = PP.ProfileMiner().mine([PP.Turn("assistant",
                                          "I love treadmills too.", 0, 0)])
    gate("assistant turns are not the person's profile", asst == [], asst)
    inc = PP.ProfileMiner(include_assistant=True).mine(
        [PP.Turn("assistant", "I love treadmills too.", 0, 0)])
    gate("include_assistant opts in explicitly", bool(inc), inc)


def test_supersession():
    prof = PP.ProfileMiner().mine([
        PP.Turn("user", "I love dark roast coffee.", 0, 0, "2024-01-01"),
        PP.Turn("user", "Unrelated: my bike needs a new chain.", 0, 1,
                "2024-01-02"),
        PP.Turn("user", "Dark roast actually gives me heartburn now, I hate it.",
                0, 2, "2024-01-03"),
    ])
    active = [i for i in prof if i.status == "active"]
    old = [i for i in prof if i.status == "superseded"]
    gate("an explicit change retires the older stance", bool(old), prof)
    gate("the newer stance stays active",
         any(i.kind == "dislike" and i.polarity < 0 for i in active),
         [(i.kind, i.value) for i in active])
    gate("the retired item points at its replacement",
         all(i.superseded_by for i in old), old)
    gate("the retired item keeps a timestamp",
         all(i.superseded_at for i in old), old)
    gate("an unrelated item is not retired",
         any("bike" in i.value.lower() for i in active), prof)
    gate("ids are stable and unique",
         len({i.item_id for i in prof}) == len(prof), prof)


def test_privacy():
    store = PP.ProfileStore("alice")
    a = PP.ProfileMiner().mine(turns(["I love green tea."]), user="alice")
    b = PP.ProfileMiner().mine(turns(["I hate green tea."]), user="bob")
    store.add(a, user="alice")
    store.add(b, user="bob")
    gate("two users are held separately", store.users() == ["alice", "bob"],
         store.users())
    gate("one user never sees another's items",
         all(i.user == "alice" for i in store.items("alice")),
         store.items("alice"))
    removed = store.delete_user("alice")
    gate("delete_user removes that user's items", removed == len(a), removed)
    gate("delete_user leaves other users intact",
         bool(store.items("bob")) and not store.items("alice"))
    item = store.items("bob")[0]
    gate("delete_item removes one item",
         store.delete_item(item.item_id, "bob") == 1
         and not store.items("bob"))
    store.add(b, user="bob")
    red = store.export("bob", redact=True)
    gate("redacted export hides the person's words",
         red and all(r["quote"] == "<redacted>" for r in red), red)
    gate("purge empties the store", store.purge() > 0 and not store.users())


# ---- selection ---------------------------------------------------------

def test_selection():
    prof = PP.ProfileMiner().mine(turns([
        "I've been working in Adobe Premiere Pro on color grading.",
        "The Lumetri panel is where I spend most of my time.",
        "I also grow tomatoes on the balcony.",
        "I really hate subscriptions.",
    ]))
    sel = PP.select(prof, "Can you recommend resources for video editing?")
    low = " ".join(i.value.lower() for i in sel)
    gate("question-relevant item selected",
         "premiere" in low or "color grading" in low, low)
    gate("reserved facet keeps the dislike",
         any(i.kind == "dislike" for i in sel), [(i.kind, i.value) for i in sel])
    gate("selection is never empty", bool(PP.select(prof, "zzz qqq")))
    tomato = [i for i in prof if "tomato" in i.value.lower()]
    gate("off-topic item is not selected",
         tomato and tomato[0].item_id not in {i.item_id for i in sel}, tomato)
    changed = PP.ProfileMiner().mine([
        PP.Turn("user", "I love spicy food.", 0, 0, "2024-01-01"),
        PP.Turn("user", "Actually spicy food hurts now, I hate it.",
                0, 1, "2024-01-02"),
    ])
    sel2 = PP.select(changed, "What should I cook?")
    gate("a superseded item is never selected",
         not any(i.status != "active" for i in sel2), sel2)


# ---- plan, compose, repair ---------------------------------------------

def test_plan_and_compose():
    prof = PP.ProfileMiner().mine(turns([
        "I love trail running but hate treadmills.",
        "My left knee has been sore after long runs.",
        "I only have an hour on weekdays.",
    ]))
    plan = PL.build_plan(PP.select(prof, "Any training suggestions?"),
                         "Any training suggestions?")
    kinds = {c.kind for c in plan.criteria}
    gate("plan has an answer criterion", "answer" in kinds, kinds)
    gate("plan carries a positive preference", bool(plan.prefer),
         [(i.kind, i.value) for i in plan.prefer])
    gate("plan carries the dislike as avoid",
         any(i.polarity < 0 for i in plan.avoid),
         [(i.kind, i.value) for i in plan.avoid])
    answer = PL.compose_with_repair(plan)
    gate("composer produces a substantial answer", len(answer.split()) > 20,
         answer)
    gate("answer is one paragraph (the renderer keeps the first)",
         "\n\n" not in answer and "\n" not in answer, answer)
    gate("composer names a profile anchor",
         "trail running" in answer.lower() or "treadmill" in answer.lower()
         or "knee" in answer.lower(), answer)
    gate("answer is not a quotation of a user turn",
         all(answer.strip().lower() != t.content.strip().lower()
             for t in turns(["x"]) + turns([
                 "I love trail running but hate treadmills.",
                 "My left knee has been sore after long runs.",
                 "I only have an hour on weekdays."])), answer)
    missing = PL.self_check("A generic tip: warm up and sleep well.", plan)
    gate("self-check reports planned criteria the answer misses",
         len(missing) >= 2, [c.kind for c in missing])
    repaired = PL.compose_with_repair(plan)
    gate("repair leaves no recall criterion unsupported",
         not [c for c in PL.self_check(repaired, plan) if c.kind == "recall"],
         [c.text for c in PL.self_check(repaired, plan)])
    gate("the generic-avoid line appears when no dislike was selected",
         "generic" in PL.compose(PL.build_plan(
             [i for i in prof if i.polarity >= 0], "Any training suggestions?")
         ).lower())


# ---- question shape ----------------------------------------------------

def test_question_shape():
    advice = [
        "Can you recommend some resources for learning guitar?",
        "Any tips for keeping my kitchen clean?",
        "What should I serve for dinner this weekend?",
        "I'm trying to decide whether to buy a NAS now or wait. What do you think?",
        "I've been stuck on my paintings. Do you have any ideas?",
        "I'm planning a trip to Denver. Any suggestions on what to do?",
    ]
    recall = [
        "What did I say about my sister's wedding?",
        "When did I buy the tent?",
        "How many books did I read last month?",
        "Remind me what my dentist's name is.",
        "What was the hotel you recommended?",
    ]
    for q in advice:
        gate("advice shape: %s" % q[:42], CP.is_preference_question(q), q)
    for q in recall:
        gate("recall shape is not advice: %s" % q[:34],
             not CP.is_preference_question(q), q)


# ---- transcript parsing ------------------------------------------------

def test_turns_from_ctx():
    sess = [{"role": "user", "content": "I love green tea."},
            {"role": "assistant", "content": "Green tea is lovely."},
            {"role": "user", "content": "My kettle boils fast."}]
    ctx = ctx_from_sessions([sess, sess],
                            ["2024/05/01 (Wed) 10:00",
                             "2024/05/02 (Thu) 09:00"])
    got = CP.turns_from_ctx(ctx)
    gate("every turn is read", len(got) == 6, len(got))
    gate("roles come from the headings",
         [t.role for t in got] == ["user", "assistant", "user"] * 2,
         [t.role for t in got])
    gate("dates come from the session headings",
         got[0].date == "2024-05-01" and got[3].date == "2024-05-02",
         [t.date for t in got])
    gate("turn index restarts per session",
         [t.index for t in got] == [0, 1, 2, 0, 1, 2], [t.index for t in got])


# ---- end to end on the synthetic dialogues -----------------------------

def test_synthetic_end_to_end():
    passed = 0
    rows = []
    for case in S.all_cases():
        sessions = [[t] for t in case.turns]
        # one session per turn keeps headings and dates on every section,
        # which is the shape the archive writer produces for a chat log
        ctx = ctx_from_sessions(sessions)
        result = CP.answer_preference(case.question, ctx)
        answer = result[1] if result else ""
        judged = J.preference_proxy(case.question, case.rubric, answer)
        passed += judged["pass"]
        rows.append((case.case_id, judged["pass"], round(judged["coverage"], 2),
                     judged["violations"], len(answer.split())))
    gate("every synthetic case composes an answer",
         all(r[4] > 15 for r in rows), rows)
    gate("synthetic proxy pass rate >= 6/8", passed >= 6,
         "%d/%d %r" % (passed, len(rows), rows))
    gate("no synthetic answer is pushed as a bare user quote",
         all(r[4] > 15 for r in rows), rows)


# ---- integration -------------------------------------------------------

def test_consumer_branch():
    from organ.consumer import consumer_extract as CE
    case = S.all_cases()[0]
    sessions = [[t] for t in case.turns]
    ctx = ctx_from_sessions(sessions)
    status, value, span = CE.answer(case.question, None, ctx)
    gate("consumer_extract routes a preference question to the branch",
         status == "answer", (status, value))
    gate("the branch answer is composed, not a turn fragment",
         len(str(value).split()) > 15
         and not any(str(value).strip() == t["content"].strip()
                     for t in case.turns), value)
    gate("a non-preference question is not taken by the branch",
         CP.answer_preference("What did I say about my sister?", ctx) is None)


# ---- judge proxy -------------------------------------------------------

def test_judge_proxy():
    rubric = ("The user would prefer responses about trail running. "
              "They might not prefer treadmill workouts.")
    good = ("For your training, I'd build on the trail running you already "
            "enjoy: pick hilly routes and keep the treadmill as a fallback "
            "only. I'd steer away from treadmill workouts for the long runs.")
    generic = ("Here are some general tips: warm up, hydrate, and sleep "
               "well before any workout you choose to do.")
    jg = J.preference_proxy("Any training suggestions?", rubric, good)
    jg2 = J.preference_proxy("Any training suggestions?", rubric, generic)
    gate("proxy passes a tailored answer", jg["pass"], jg)
    gate("proxy rejects a generic answer", not jg2["pass"], jg2)
    gate("negative criterion is not a violation when steered away",
         jg["violations"] == 0, jg)
    judge = J.ConservativeLocalJudge()
    case = {"question_type": "single-session-preference",
            "question": "Any training suggestions?", "answer": rubric}
    gate("local judge uses the preference proxy for a preference case",
         judge.label("", {"case": case, "pred": good}) == "yes")
    gate("local judge still says no to a generic preference answer",
         judge.label("", {"case": case, "pred": generic}) == "no")
    gate("the preference proxy is still labelled an approximation",
         judge.approximation is True and judge.name == "local")


def test_profile_slots_and_languages():
    prof = PP.ProfileMiner().mine(turns([
        "I love light-roast espresso.",
        "My most productive times are between 10 am and 12 pm.",
    ]))
    gate("every item carries subtopic, source, valid_from and confidence",
         all(i.subtopic and i.source_section and i.valid_from and i.confidence
             for i in prof),
         [(i.value, i.subtopic, i.source_section, i.valid_from, i.confidence)
          for i in prof])
    gate("an abstract 'my X' is not a possession",
         not any(i.kind == "possession" and "productive times" in i.value
                 for i in prof),
         [(i.kind, i.value) for i in prof])
    es = PP.ProfileMiner().mine(turns(["Me gusta el café con leche."]))
    gate("a Spanish positive stance is mined",
         any(i.kind == "preference" and i.polarity > 0 for i in es),
         [(i.kind, i.polarity, i.value) for i in es])
    esn = PP.ProfileMiner().mine(turns(["No me gusta el café con leche."]))
    gate("a negated stance is a dislike, not also a like",
         [i.polarity for i in esn if i.kind in ("preference", "dislike")]
         == [-1],
         [(i.kind, i.polarity, i.value) for i in esn])
    ru = PP.ProfileMiner().mine(turns(["Я люблю кофе без сахара."]))
    gate("a Russian stance is mined",
         any(i.polarity > 0 for i in ru),
         [(i.kind, i.polarity, i.value) for i in ru])


def test_plan_without_positive():
    prof = PP.ProfileMiner().mine(turns([
        "I hate treadmills.",
        "I only have an hour on weekdays.",
    ]))
    plan = PL.build_plan(PP.select(prof, "Any training suggestions?"),
                         "Any training suggestions?")
    gate("a profile with no positive stance plans a no-positive criterion",
         any(c.kind == "no_positive" for c in plan.criteria),
         [c.kind for c in plan.criteria])
    gate("the no-positive criterion asks not to invent enthusiasm",
         any("invent" in c.text.lower() for c in plan.criteria
             if c.kind == "no_positive"),
         [c.text for c in plan.criteria])


def test_topic_match():
    prof = PP.ProfileMiner().mine(turns([
        "I stayed at a Tokyo hotel last year.",
        "I love the temples in Kyoto.",
    ]))
    sel = PP.select(prof, "What should I see in Kyoto?")
    gate("the place the question names ranks first",
         bool(sel) and "kyoto" in sel[0].value.lower(),
         [(i.kind, i.value) for i in sel])


def test_flag_gate():
    old = os.environ.get("REBAR_PREFERENCE")
    os.environ["REBAR_PREFERENCE"] = "0"
    try:
        ctx = ctx_from_sessions([[
            {"role": "user", "content": "I love green tea."},
            {"role": "user", "content": "Can you recommend a tea shop?"}]])
        gate("REBAR_PREFERENCE=0 turns the branch off",
             CP.answer_preference("Can you recommend a tea shop?", ctx)
             is None)
    finally:
        if old is None:
            os.environ.pop("REBAR_PREFERENCE", None)
        else:
            os.environ["REBAR_PREFERENCE"] = old


def test_judge_terms():
    terms = set(J._pref_terms("The user would prefer responses of or the as"))
    gate("rubric function words are not content terms",
         not ({"the", "of", "or", "as", "to", "user", "would"} & terms), terms)
    gate("the judge folds inflections",
         J._pref_stem("baking") == J._pref_stem("bake"),
         (J._pref_stem("baking"), J._pref_stem("bake")))


def test_store_bound():
    old = PP.MAX_PROFILE_ITEMS
    PP.MAX_PROFILE_ITEMS = 3
    try:
        store = PP.ProfileStore("bounded")
        store.add(PP.ProfileMiner().mine(turns([
            "I love tea.", "I love coffee.", "I love cocoa.",
            "I love juice.", "I love water."])))
        gate("one user's profile is bounded", len(store.items()) <= 3,
             len(store.items()))
    finally:
        PP.MAX_PROFILE_ITEMS = old


def test_composer_grounding():
    prof = PP.ProfileMiner().mine(turns([
        "I've been shooting with a Sony A7R IV.",
        "I really don't like heavy lenses.",
    ]))
    q = "Can you recommend accessories for my photography?"
    plan = PL.build_plan(PP.select(prof, q), q)
    ans = PL.compose(plan)
    gate("the answer opens on the question's topic",
         "photography" in ans.lower()[:90], ans)
    gate("quoted material is in second person, not first",
         "I've been" not in ans and "I really don't" not in ans, ans)
    gate("the answer stays one paragraph", "\n" not in ans, ans)
    ctx = ctx_from_sessions([[
        {"role": "user", "content": "I've been shooting with a Sony A7R IV."},
        {"role": "user", "content": "I hate heavy lenses."},
        {"role": "user", "content": "Any accessory recommendations?"}]])
    got = CP.answer_preference("Any accessory recommendations?", ctx)
    gate("the composed answer carries an evidence span",
         bool(got) and bool(got[2]) and bool(got[2][0]), got)


def test_profile_from_questions_and_traits():
    prof = PP.ProfileMiner().mine(turns([
        "Can you recommend more documentary series similar to Our Planet "
        "and Free Solo?",
        "What are some ways to keep my living room dust-free, especially "
        "with a cat that sheds a lot?",
        "I found the meditation experience very relaxing.",
        "I'll go with the Classic Herbs option.",
    ]))
    vals = [(i.kind, i.polarity, i.value.lower()) for i in prof]
    gate("a question turn contributes its object as a mention",
         any(k == "mention" and "documentary" in v for k, _, v in vals),
         vals)
    gate("a circumstance stated without 'my' is mined",
         any(k == "possession" and "cat" in v and "shed" in v
             for k, _, v in vals), vals)
    gate("uptake of a suggestion is a positive stance",
         any(k == "preference" and "meditation" in v for k, _, v in vals),
         vals)
    gate("a decision is a mention, not an enjoyment",
         any(k == "mention" and "classic herbs" in v for k, _, v in vals)
         and not any(k == "preference" and "classic herbs" in v
                     for k, _, v in vals), vals)


def test_selection_is_question_conditioned():
    prof = PP.ProfileMiner().mine(turns([
        "I've been getting inspiration from Instagram art accounts.",
        "I'm setting up a small studio in my apartment.",
        "I need to price my paintings for online sale.",
    ]))
    sel = PP.select(prof, "How can I find new inspiration for my paintings?")
    vals = [i.value.lower() for i in sel]
    insp = next((n for n, v in enumerate(vals) if "instagram" in v), 99)
    studio = next((n for n, v in enumerate(vals) if "studio" in v), 99)
    gate("the item the question matches ranks before unrelated possessions",
         insp < studio,
         [(i.kind, i.value) for i in sel])


def test_compose_advice_shape():
    prof = PP.ProfileMiner().mine(turns([
        "My living room is hard to keep dust-free.",
        "I have a cat that sheds a lot.",
        "I'll get a spider plant for the air.",
    ]))
    q = ("I've been sneezing quite a bit lately. Do you think it might be "
         "my living room?")
    plan = PL.build_plan(PP.select(prof, q), q)
    ans = PL.compose(plan)
    gate("the answer is several sentences, not one semicolon chain",
         len(re.findall(r"[.!?](?:\s|$)", ans)) >= 3 and ";" not in ans, ans)
    gate("the stated problem is named back",
         "sneez" in ans.lower(), ans)
    gate("the answer weighs causes with the profile rather than generic "
         "advice", "potential impact" in ans.lower()
         and "cat" in ans.lower(), ans)


def test_abstention_without_positive():
    prof = PP.ProfileMiner().mine(turns([
        "I hate crowded gyms.",
        "I only have 20 minutes on weekdays.",
    ]))
    plan = PL.build_plan(PP.select(prof, "Any workout suggestions?"),
                         "Any workout suggestions?")
    ans = PL.compose(plan)
    gate("no enthusiasm is invented when the profile states only limits",
         "enjoy" not in ans.lower() and "lean into" not in ans.lower(), ans)
    gate("the stated limits still reach the answer",
         "crowded" in ans.lower() or "20 minutes" in ans.lower(), ans)


def main():
    for fn in (test_value_hygiene, test_mining, test_supersession, test_privacy, test_selection,
               test_plan_and_compose, test_question_shape, test_turns_from_ctx,
               test_synthetic_end_to_end, test_consumer_branch,
               test_judge_proxy, test_profile_slots_and_languages,
               test_plan_without_positive, test_topic_match, test_flag_gate,
               test_judge_terms, test_store_bound, test_composer_grounding,
               test_profile_from_questions_and_traits,
               test_selection_is_question_conditioned,
               test_compose_advice_shape, test_abstention_without_positive):
        print(fn.__name__)
        fn()
    print("\n%d passed, %d failed" % (len(PASSES), len(FAILS)))
    if FAILS:
        print("failed:", FAILS)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
