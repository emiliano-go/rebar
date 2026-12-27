# Repo MCP smoke test

A tiny stdio MCP server used to test whether a model + harness can clone and
review a codebase with no docs.

## Server tools

- `repo_clone(url, dest?)` — clone a URL or local git repo under `REPO_MCP_WORK`
- `repo_tree(path, max_files?)` — list tracked files
- `repo_read(path, file, start_line?, max_chars?)` — read with line numbers
- `repo_search(path, query, max_hits?)` — literal search over tracked files

No docs, no pre-index, no shell expansion; stdlib only.

## Test run

The fixture repo can be recreated with `make_fixture.sh`. DSH headless was
pointed at the server with `dsh-patch.yml` plus a provider override from the
user's local profile; the model then received:

> Use the repo-smoke MCP server to clone /tmp/rebar-arch-fixture and give me
> an architectural overview of that codebase. There are no docs; inspect the
> source with the repo tools and cite file paths. Do not guess.

Observed tool sequence: `repo_clone` -> `repo_tree` -> `repo_read` for all
eight tracked files -> final architecture answer. The full event trace is in
`dsh_arch_test.jsonl`; the final answer is in `result.md`.
