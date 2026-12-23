#!/usr/bin/env bash
# Commit to `main` a snapshot of the committed state of `dev` without the paths of paths.txt.
# Never touches the working tree or the index, so running jobs are safe. Does not push.
#   bash .internal/publish_main.sh "commit message"
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
msg=${1:?commit message}
[ "$(git branch --show-current)" != main ] || { echo "main is checked out here: switch to dev" >&2; exit 1; }
list=$(git show dev:.internal/paths.txt | grep -v '^#')
GIT_INDEX_FILE=$(mktemp -u); export GIT_INDEX_FILE
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git read-tree dev
while IFS= read -r path; do git rm -rq --cached -- "$path"; done <<< "$list"
tree=$(git write-tree)
[ "$tree" != "$(git rev-parse main^{tree})" ] || { echo "main is already up to date"; exit 0; }
commit=$(printf '%s\n' "$msg" | git commit-tree "$tree" -p main)
git update-ref refs/heads/main "$commit" "$(git rev-parse main)"
git log --oneline -1 main
git diff --stat main~1 main | tail -1
