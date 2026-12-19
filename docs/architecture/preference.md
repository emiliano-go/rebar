# Preference profiles and advice

A preference question ("can you recommend...", "what should I...", "any tips for...") has no single fact as its answer. The answer is advice shaped by everything the person already said: what they like and dislike, what they own, what they have been doing, what limits them and what they are aiming at. The consumer's preference branch builds that answer in four measurable stages:

```
transcript turns -> profile items -> selection -> rubric plan -> composer -> self-check
```

The code is `organ/consumer/consumer_preference.py` (branch and transcript parsing), `organ/consumer/preference_profile.py` (mining, supersession, per-user store, selection) and `organ/consumer/preference_plan.py` (focus, plan, compose, repair). The branch returns `None` whenever the archive is not a conversation, the question is not advice-seeking, or the profile is too thin, so the consumer's existing order is unchanged when it does not fire.

## Profile items

One `ProfileItem` is one typed thing the person said, with the fields a planner needs rather than a bag of keywords:

| Field | Meaning |
|---|---|
| `kind` | `preference`, `dislike`, `constraint`, `activity`, `goal`, `possession`, `mention` |
| `polarity` | `+1` toward, `-1` away, `0` neutral circumstance |
| `value`, `quote` | The cleaned object and the sentence it came from |
| `topic`, `subtopic` | Broad slot and the facet inside it, both stemmed |
| `entities` | Proper names, quoted titles and technical names in the turn |
| `context` | The when/where/why around the statement |
| `source`, `source_section` | Archive file and session section it came from |
| `date`, `valid_from` | Turn date, and when the item starts being true |
| `strength`, `confidence` | Cue strength, and the miner's confidence in the item |
| `status`, `superseded_by`, `superseded_at` | The correction edge, kept as history |

Extraction is ordinary language, not a benchmark's vocabulary: stance cues ("I love", "I'm into", "I'd steer clear of", "no me gusta", "люблю", "我喜欢"), possessions ("my walnut dresser"), activities ("I just finished Our Planet") and circumstances ("X has been affecting my sleep"). Values are cleaned of clause glue and request tails, and a possessive that is a clause fragment ("my most productive times") is not a possession.

Two less explicit sources are mined beside the stance cues. A question turn ("can you recommend more series like Our Planet?") contributes its object as a mention: asking about something is an interest even when the turn states no stance, and the frame ("can you suggest some") is stripped first. A circumstance stated without "my" ("with a cat that sheds a lot") is kept as a possession so an answer can take it into account. Uptake of a suggestion ("I found it relaxing", "I'll go with X") is a stance or a mention, never a claimed enthusiasm.

A later statement on the same family and topic retires the older item through `supersede()`: a same-value restatement merges into the newer item, a polarity flip or an explicit change cue ("now", "instead", "used to") supersedes, and an unrelated interest with the same topic word survives. Superseded items stay for deletion and history; selection only sees active ones. Ties in selection go to the more recent item.

The Rust event organ can also emit stance claims, but joining them into this profile measured worse on LongMemEval preference questions, so that path is deferred and the in-process miner is the only profile source.

## Privacy, isolation and bounds

The profile is derived per request from the user's own archive and held in memory only: nothing is written to disk by this pipeline. `ProfileStore` is keyed by user id (`ctx["user"]`, falling back to `default`), `delete_item` / `delete_user` / `purge` are first-class, and `export(redact=True)` hides quotes. Mining is bounded by turn and character caps, and each user's store is capped by `MAX_PROFILE_ITEMS` (oldest superseded items dropped first), so a long archive cannot turn one request into an unbounded allocation.

## Selection

`select()` ranks active items against the question with stemmed lexical overlap, concept neighbourhoods, question-focus weighting and an entity boost when the question names a proper noun. Direct overlap outweighs a concept-neighbourhood match, so a chain of loosely related items cannot outrank the one that shares the question's own words. A few slots are reserved so the person's dislikes and limits are carried even when the question never names them. Selection is diversified: at most two items per topic, at most two raw mentions, and an item whose vocabulary is already covered by an earlier one is dropped. Non-stance reserved slots must still match the question's topic; a dislike or constraint may ride without one.

## Rubric plan

`build_plan()` turns the selected items into ordered criteria: what to recall, what to prefer, what to avoid, what constraint to respect, and what the answer itself must be concrete about. Recall keeps the selection's relevance order instead of re-sorting by item kind, because the ranking is the only evidence of what the question matched. When the profile has no positive stance at all, the plan adds a `no_positive` criterion ("do not invent a positive preference"), so an answer built only from limits says so instead of fabricating enthusiasm. The criteria are both the composer's outline and the self-check's checklist.

## Composer

`compose()` writes one paragraph (the consumer's canonical renderer keeps the first) made of several sentences: it opens on the question's own topic, grounds the advice in the person's named things, frames each item by what it is (a possession is built on, a past activity is something you have been doing, a goal is aimed at), quotes material back in second person, steers away from dislikes, and ends on one concrete next step. When the question states a problem ("battery life", "sneezing") the answer names it back and weighs the possible causes from the profile instead of giving generic advice. A small set of ordinary advice predicates (keep it healthy, check compatibility and quality, stay in the same style and theme) elaborates the domains already present in the question and items; they never introduce a fact. `compose_with_repair()` then runs `self_check()` (lexical support per criterion) and appends a framed sentence for any planned material the draft missed. The branch returns an evidence span beside the text, so a caller can cite the turn the advice was grounded in.

## Measuring it

The preference proxy in `tool_system/lme_judge.py` is the deterministic approximation of the official preference judge: it splits the gold rubric into criteria with polarity, drops framing words, folds inflections, requires enough of a positive criterion's content terms in the answer, and counts a negative criterion as a violation only when the answer pushes it without a steering cue. It is always labelled an approximation; EM/F1 and the official prompts are untouched by it. `tool_system/lme_report.py` pairs runs on `(qid, seed, repeat)` and reports per-type deltas, determinism and error clusters.

Environment: `REBAR_PREFERENCE` is the branch's kill switch (unset or any truthy value keeps it on, `0/off/false/no` disables it), and `REBAR_PREF_DEBUG` names a file that receives one JSON line of pipeline detail per turn. The gates are `tool_system/preference_consumer_test.py` (synthetic dialogues, no benchmark row) and `tool_system/lme_judge_test.py`.
