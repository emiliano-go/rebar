# Widget service

Widget serves widget documents over HTTP.

## Quick start
    python -m widget serve --port 8080

## Configuration
Settings come from `config.json`; the retry section is documented in
`docs/architecture.md`.

## Tests
    python -m pytest tests
