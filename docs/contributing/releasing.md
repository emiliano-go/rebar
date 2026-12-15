# Releasing

Rebar releases in two independent rhythms: code (this repository) and model arms (weights published as GitHub releases, documented in [The model](../architecture/model.md#the-download)).

## Code

1. Land the change with its gate (see [Testing](testing.md)).
2. Regenerate the reference in the same commit: `python tool_system/gen_docs.py`.
3. Update `CHANGELOG.md` at the root. The site's changelog page is a copy refreshed from it at build time, so the root file is the single source.
4. Push `master`; the docs workflow rebuilds and deploys the site.

## Model arms

An arm is published only after it earns it: the frozen battery must hold (recall and precision rows recorded in the release notes), determinism is argmax with no sampling, and the release page states file size, sha256, parameter count, and licence. Retraining never replaces a serving arm in place; the new arm is scored against the gates (moments plus battery, both must hold) and promoted explicitly. The Rust decoder weights dump is regenerated from the serving checkpoint at bootstrap, never hand-edited.

## The site

`python3 -m zensical build --strict` must pass clean before any push that touches `docs/`. The deploy workflow (`.github/workflows/docs.yml`) builds on every push to `master` and deploys to GitHub Pages. The site is served at `https://rebar.emiliano-go.com/`, carried by `docs/CNAME` and `site_url` in `zensical.toml`; the repository Pages settings must keep the same custom domain. A Cloudflare Pages build uses the command `python3 -m pip install -r requirements-docs.txt && cp CHANGELOG.md docs/changelog.md && python3 -m zensical build --strict` with `site` as the output directory.
