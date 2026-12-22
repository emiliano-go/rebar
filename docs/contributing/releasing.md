# Releasing

REBAR releases code and quantized model artifacts on independent tracks.

## 1. Code Release Checklist

1. Land changes with passing unit, Rust, and end-to-end suites (see [Testing](testing.md)).
2. Regenerate reference documentation if routes, CLI flags, or env vars changed:
   ```bash
   .venv/bin/python tool_system/gen_docs.py
   ```
3. Verify zero broken links or warnings:
   ```bash
   python3 -m zensical build --strict
   ```
4. Update `docs/changelog.md` with the release summary.
5. Push to `master`; `.github/workflows/docs.yml` builds and deploys the documentation site to `https://rebar.emiliano-go.com/`.

## 2. Model Artifact Promotion

- **Core & 5th Head weights**: Exported quantized artifacts (`ModernBERT-base` CQ3 `64.8 MiB` / CQ2-QAT `51.6 MiB`, 5th Head `6.17 MiB`, `SigLIP 2` `25 MB` CQ2 / `37 MB` CQ3) must record exact byte size, SHA-256 checksum, quantization format, and license.
- **Personal heads (`songe`)**: Never overwrite a serving head in place; promotion requires passing the dual-veto gate (personal moments + base battery) with atomic pointer swap and rollback copy retained.
