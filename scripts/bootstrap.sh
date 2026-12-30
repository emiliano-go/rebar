#!/usr/bin/env bash
# Rebar bootstrap: from a bare checkout to a model that answers, one command.
#
#   bash scripts/bootstrap.sh
#
# Steps, stopping at the first failure:
#   1. check python 3.10 or newer
#   2. create .venv next to this repo
#   3. install the model libraries (numpy, tokenizers, safetensors, ONNX Runtime)
#   4. install rebar-tools (the tool package + MCP server) from GitHub
#   5. build the Rust organ and decoder (cargo, if present)
#
# Nothing goes system-wide. Re-running skips whatever already worked; pass
# --force to redo every step.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV=".venv"
FORCE=0

for arg in "$@"; do
  case "$arg" in
    --force|-f) FORCE=1 ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n== %s\n' "$1"; }
ok()  { printf '   %s\n' "$1"; }
die() { printf '\nstopped: %s\n' "$1" >&2; exit 1; }

# ---------------------------------------------------------------- 1. python
say "python"
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || die "no $PY on PATH; install python 3.10 or newer"
"$PY" - <<'PY' || die "python is older than 3.10"
import sys
sys.exit(0 if sys.version_info >= (3, 10) else 1)
PY
ok "$("$PY" -c 'import platform; print(platform.python_version())') at $(command -v "$PY")"

# ------------------------------------------------------------------ 2. venv
say "virtual environment"
if [ -x "$VENV/bin/python" ] && [ "$FORCE" = 0 ]; then
  ok "$VENV already there"
else
  [ "$FORCE" = 1 ] && rm -rf "$VENV"
  "$PY" -m venv "$VENV" || die "could not create $VENV; install python3-venv"
  ok "created $VENV"
fi
VPY="$VENV/bin/python"
VPIP="$VENV/bin/pip"
"$VPIP" install --quiet --upgrade pip
"$VPIP" install --quiet scikit-learn   # document turns lazy-import it (docs layer)

# --------------------------------------------------------------- 3. libraries
say "model libraries (no torch: the models run on Rust and ONNX Runtime)"
"$VPIP" install --quiet numpy tokenizers safetensors huggingface_hub onnxruntime
ok "installed"

# ------------------------------------------------------------- 4. rebartools
say "rebar-tools, the record tools and their MCP server"
if "$VPY" -c 'import rebar_mcp_server' >/dev/null 2>&1 && [ "$FORCE" = 0 ]; then
  ok "already installed"
else
  # pin a commit for a reproducible install; main tracks the tools repo
  REBARTOOLS_COMMIT="${REBARTOOLS_COMMIT:-main}"
  "$VPIP" install --quiet \
    "git+https://github.com/emiliano-go/rebar-mcp@${REBARTOOLS_COMMIT}" \
    || die "could not install rebar-tools; check network access to github.com"
  ok "installed rebar-tools from github.com/emiliano-go/rebar-mcp@${REBARTOOLS_COMMIT}"
fi

# ---------------------------------------------------------------- 5. rust
say "rust organ + decoder"
if command -v cargo >/dev/null 2>&1; then
  cargo build --release --quiet --manifest-path organ-rs/Cargo.toml \
    && ok "organ-rs built (required to serve documents)" \
    || die "organ-rs build failed"
  cargo build --release --quiet --manifest-path encoder-rs/Cargo.toml \
    && ok "encoder-rs built (runs every encoder model)" \
    || die "encoder-rs build failed"
  cargo build --release --quiet --manifest-path decoder-rs/Cargo.toml \
    && ok "decoder-rs built (CQ, pointer-copy, vision and grammar ABI)" \
    || die "decoder-rs build failed"
  cargo build --release --quiet --manifest-path tokenizer-rs/Cargo.toml \
    && ok "tokenizer-rs built (compact mmap tokenizers)" \
    || die "tokenizer-rs build failed"
else
  say "no cargo on PATH: install Rust (https://rustup.rs); the Rust organ is required to serve documents"
fi

cat <<'DONE'

Ready. The command worth remembering:

  .venv/bin/python run_suites.py

Docs: docs/start-here/quickstart.md and docs/architecture/model.md
DONE
