# How the heads learn to read

The system must understand how a sentence is COMPOSED, not match cases. For each stated part it learns:

| It learns | The question |
|---|---|
| **Act**, of the whole sentence | does it give information, want information, or want something done? |
| **Link** | which thing does "12" belong to? |
| **Role** | is it a price, a count, a date, a length of time, a person, a place or a code? |
| **Status** | did it happen, is it planned, is it needed, or is it just true? |

- Heads read; code only does the exact part (arithmetic, calendar, formats). The big loop runs it all.
- A failing sentence is never patched in code and never added to training. It only measures.
- Data: Dory writes scenes drawn at random by code, each with a twin (same words, other roles). Kept only if a blind reading recovers the scene.
- Exam: topics, role pairs and message sizes kept out of training. Unseen sets are used once.
- Stay regex (decided): API keys, credentials, IDs, machine formats.
Code: `training/understand/compose_data.py` writes the scenes, `compose_exam.py` scores the kept-out ones,
`organ/graph/meaning.py` holds the descriptions the head ranks.
