#!/usr/bin/env bash
# Show what teammates pushed (commits + BOARD.md changes), then rebase onto origin/main.
# Run at least every 2 minutes and before every push. Set RC_PERSON=<YourName> to see messages addressed to you.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

git fetch --quiet origin main
new_commits=$(git log --oneline HEAD..origin/main)
if [ -n "$new_commits" ]; then
  echo "== New commits on origin/main =="
  echo "$new_commits"
  if ! git diff --quiet HEAD...origin/main -- BOARD.md; then
    echo "== BOARD.md changes =="
    git diff --no-color HEAD...origin/main -- BOARD.md | grep -E '^[+-][^+-]' || true
  fi
else
  echo "== Up to date with origin/main =="
fi

branch=$(git rev-parse --abbrev-ref HEAD)
if [ "$branch" != "main" ]; then
  echo "WARNING: on branch $branch, not main; not rebasing." >&2
  exit 0
fi
git pull --quiet --rebase --autostash origin main

if [ -n "${RC_PERSON:-}" ]; then
  echo "== Messages for @${RC_PERSON} =="
  grep -n "@${RC_PERSON}\b" BOARD.md || echo "(none)"
fi
