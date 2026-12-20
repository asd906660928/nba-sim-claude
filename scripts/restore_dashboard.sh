#!/usr/bin/env bash
# Bring back the dashboard data (site/data) from the 'dashboard' branch so incremental exports keep history.
set -euo pipefail
mkdir -p site/data
if git ls-remote --exit-code --heads origin dashboard >/dev/null 2>&1; then
  git fetch -q --depth 1 origin dashboard
  git archive FETCH_HEAD data | tar -x -C site
  echo "restored $(ls site/data | wc -l) dashboard files"
else
  echo "no dashboard branch yet"
fi
