#!/usr/bin/env bash
# Publish site/index.html + site/data + the latest report to the 'dashboard' branch as a single commit
# (force-pushed, so the large daily JSON files never pile up in the repository history).
set -euo pipefail
REMOTE="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
TMP="$(mktemp -d)"
mkdir -p "$TMP/data"
cp site/index.html "$TMP/"
cp site/data/*.json "$TMP/data/" 2>/dev/null || true
[ -f reports/latest.md ] && cp reports/latest.md "$TMP/report.md"
cd "$TMP"
git init -q
git checkout -q -b dashboard
git add -A
git -c user.name="nba-sim-claude[bot]" -c user.email="nba-sim-claude@users.noreply.github.com" \
  commit -q -m "dashboard $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "$REMOTE" dashboard
echo "dashboard published"
