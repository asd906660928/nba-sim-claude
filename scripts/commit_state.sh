#!/usr/bin/env bash
# Commit model state, inputs, reports and back-test caches to the default branch, retrying on races.
set -euo pipefail
MSG="${1:-auto run}"
git config user.name "nba-sim-claude[bot]"
git config user.email "nba-sim-claude@users.noreply.github.com"
git add -A data reports || true
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -q -m "$MSG"
BR="${GITHUB_REF_NAME:-main}"
for i in 1 2 3 4; do
  if git pull -q --rebase origin "$BR" && git push -q origin "HEAD:$BR"; then echo "pushed"; exit 0; fi
  echo "push failed, retry $i"; sleep $((i * 7))
done
exit 1
