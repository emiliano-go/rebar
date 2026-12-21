#!/usr/bin/env bash
# Repo hygiene cleanup for the rebar main checkout.
#
# Dry-run by default: it prints every action and changes nothing.  With
# --apply it removes only:
#   1. seven unreferenced scratch files at the repository root,
#   2. research/jepa-rust/target/ (generated build directory),
#   3. local branches merged into master and checked out nowhere,
#   4. worktrees whose HEAD is merged into master AND whose working tree is
#      completely clean (no modified, staged or untracked files).
#
# It never force-removes anything, never removes a dirty worktree, never
# removes the main worktree or the worktree it is called from, and never
# touches research artifacts.  --cache additionally removes the ignored
# .cache/ directory.
#
# Usage:
#   cleanup.sh [--apply] [--cache] [--root PATH]
#
# Exit codes: 0 success, 1 usage/root error, 2 git command failed.

set -euo pipefail

APPLY=0
CACHE=0
ROOT=""

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --apply) APPLY=1 ;;
        --cache) CACHE=1 ;;
        --root) shift; ROOT="${1:-}" ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
    shift
done

if [ -z "$ROOT" ]; then
    # awk exits after the first record, so git gets SIGPIPE; keep pipefail
    # from turning that into a script failure.
    ROOT=$(git worktree list --porcelain | awk '/^worktree /{print $2; exit}' || true)
fi
if [ -z "$ROOT" ] || ! git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "not a git worktree: ${ROOT:-<empty>}" >&2
    exit 1
fi
ROOT=$(cd "$ROOT" && pwd -P)

# The main worktree is the one that owns the shared git dir.
MAIN=$(git -C "$ROOT" worktree list --porcelain | awk '/^worktree /{print $2; exit}' || true)
CALLER=$(git rev-parse --show-toplevel 2>/dev/null || true)

if [ "$APPLY" -eq 1 ]; then
    echo "APPLY  root=$ROOT"
else
    echo "DRY-RUN root=$ROOT (pass --apply to act)"
fi

run() {
    if [ "$APPLY" -eq 1 ]; then
        "$@"
    else
        echo "  would run: $*"
    fi
}

removed_files=0
removed_wts=0
removed_branches=0
kept_wts=0

# ---------------------------------------------------------------- scratch ---
SCRATCH=(
    add.out
    cf.out
    harvest.pid
    lean_out3.txt
    list.out
    rm.out
    server_qwen.pid
)
echo
echo "[1] unreferenced root scratch"
for f in "${SCRATCH[@]}"; do
    if [ -e "$ROOT/$f" ]; then
        echo "  remove $f"
        run rm -f "$ROOT/$f"
        removed_files=$((removed_files + 1))
    fi
done

JEPA_TARGET="$ROOT/research/jepa-rust/target"
echo
echo "[2] generated build directory"
if [ -d "$JEPA_TARGET" ]; then
    echo "  remove research/jepa-rust/target/"
    run rm -rf "$JEPA_TARGET"
    removed_files=$((removed_files + 1))
else
    echo "  absent"
fi

# -------------------------------------------------------------- worktrees ---
echo
echo "[3] merged, clean worktrees"
# Branches of worktrees that are kept here are not offered for deletion
# below, even though the branch is merged: the branch is still checked out.
KEEP_BRANCHES=$(mktemp)
trap 'rm -f "$KEEP_BRANCHES"' EXIT

keep_wt() {
    local wt="$1" why="$2" b
    b=$(git -C "$wt" symbolic-ref --short -q HEAD 2>/dev/null || true)
    [ -n "$b" ] && printf '%s\n' "$b" >> "$KEEP_BRANCHES"
    echo "  keep ($why) $wt"
    kept_wts=$((kept_wts + 1))
}

while IFS= read -r wt; do
    [ -n "$wt" ] || continue
    [ "$wt" = "$MAIN" ] && continue
    [ -n "$CALLER" ] && [ "$wt" = "$CALLER" ] && continue
    if ! head=$(git -C "$wt" rev-parse HEAD 2>/dev/null); then
        keep_wt "$wt" "unreadable"
        continue
    fi
    if ! git -C "$ROOT" merge-base --is-ancestor "$head" master; then
        keep_wt "$wt" "unmerged"
        continue
    fi
    if [ -n "$(git -C "$wt" status --porcelain 2>/dev/null)" ]; then
        keep_wt "$wt" "dirty or untracked"
        continue
    fi
    echo "  remove worktree $wt @ $(git -C "$wt" rev-parse --short HEAD)"
    run git -C "$ROOT" worktree remove "$wt"
    removed_wts=$((removed_wts + 1))
done < <(git -C "$ROOT" worktree list --porcelain | awk '/^worktree /{print $2}')

# --------------------------------------------------------------- branches ---
echo
echo "[4] merged local branches checked out nowhere"
while IFS= read -r b; do
    [ -n "$b" ] || continue
    [ "$b" = "master" ] && continue
    [ "$b" = "$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)" ] && continue
    if grep -qxF "$b" "$KEEP_BRANCHES"; then
        continue
    fi
    echo "  delete branch $b"
    run git -C "$ROOT" branch -d "$b"
    removed_branches=$((removed_branches + 1))
done < <(git -C "$ROOT" branch --merged master --format='%(refname:short)')

# ------------------------------------------------------------------ cache ---
if [ "$CACHE" -eq 1 ]; then
    echo
    echo "[5] ignored cache"
    if [ -d "$ROOT/.cache" ]; then
        echo "  remove .cache/"
        run rm -rf "$ROOT/.cache"
        removed_files=$((removed_files + 1))
    fi
fi

echo
echo "summary: files/dirs=$removed_files worktrees=$removed_wts branches=$removed_branches kept_worktrees=$kept_wts"
if [ "$APPLY" -eq 0 ]; then
    echo "Nothing changed. Re-run with --apply to execute."
fi
