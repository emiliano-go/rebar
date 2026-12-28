<!-- description: How reply text is built: message keys and slots in code, all wording in one catalog per language. -->

# Replies and languages

Code never holds reply sentences. It names a message key and fills named slots; the wording lives
in `core_py/locales/<language>.json`.

- Adding a language means adding one catalog file.
- A missing catalog, key or slot is an error. There is no fallback to English.
- Numbers, money, dates, times, plural forms and list joining follow the catalog's patterns.
- Several wordings per key give variety. The same request gets the same wording.
- Evidence is never edited: quoted lines, values and source links are placed as they are.

The reply style is a plain explanatory voice: full sentences, and totals shown as a sentence or a
table depending on how many items there are.

Catalogs exist for English and Spanish. Some producer strings, such as code review report bodies,
are still written in English in code.

Set the default language with `REBAR_REPLY_LANG`. A request to switch language during a chat holds
for the rest of that chat.
