#!/usr/bin/env bash
# Commit model state, inputs, reports and back-test caches to the branch, retrying when another run pushed first.
#
# Runs share one concurrency group and check out the branch head when they start (not the commit that triggered
# them), so a race is rare. When it happens the commit is rebased onto the new head:
#   - data/raw/lines_hist.csv is append-only and is merged row by row (scripts/merge_lines_hist.py, .gitattributes);
#   - any other conflict means two runs rebuilt the same state from the same base. Merging generated state is not
#     safe, so the rebase is aborted, nothing is pushed and the step fails. Every step is idempotent, so the next
#     run redoes the work on the new head.
set -euo pipefail
MSG="${1:-auto run}"
BR="${GITHUB_REF_NAME:-main}"
SLEEP="${COMMIT_STATE_RETRY_SLEEP:-7}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

git config user.name "nba-sim-claude[bot]"
git config user.email "nba-sim-claude@users.noreply.github.com"
git config merge.lines-hist.name "row-wise union of data/raw/lines_hist.csv"
git config merge.lines-hist.driver "python3 '$ROOT/scripts/merge_lines_hist.py' %O %A %B"

paths=()
for p in data reports; do [ -e "$p" ] && paths+=("$p"); done
[ ${#paths[@]} -gt 0 ] && git add -A -- "${paths[@]}"
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -q -m "$MSG"

for i in 1 2 3 4; do
  if ! git fetch -q origin "$BR"; then
    echo "fetch failed, retry $i"; sleep $((i * SLEEP)); continue
  fi
  if ! out="$(git rebase -q FETCH_HEAD 2>&1)"; then
    conflicts="$(git diff --name-only --diff-filter=U)"
    if [ -n "$conflicts" ]; then
      echo "conflict with commits pushed to $BR meanwhile, in:"; echo "$conflicts" | sed 's/^/  /'
    else
      echo "$out"
    fi
    git rebase --abort || true
    echo "rebase aborted, nothing pushed; the next run redoes this work on the new head" >&2
    exit 1
  fi
  if git push -q origin "HEAD:$BR"; then echo "pushed"; exit 0; fi
  echo "push failed, retry $i"; sleep $((i * SLEEP))
done
echo "giving up after 4 attempts" >&2
exit 1
