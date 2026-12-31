#!/bin/bash
# chain.sh <first worktree>: merge each part into the next one
S=/tmp/claude-0/s/227662069298/scratchpad; go=0; p=""
for w in cut1 cut4 cut5 cut6 cut7 cut8a cut8 cut9 cut10 cut11 cut12 site1 site2 site3; do
  if [ $go = 1 ]; then git -C $S/$w merge --no-edit "$p" 2>&1 | grep -E "CONFLICT|Merge made|up to date|error" | sed "s/^/$w /"; [ -n "$(git -C $S/$w diff --name-only --diff-filter=U)" ] && exit 1; fi
  [ $w = $1 ] && go=1; p=$(git -C $S/$w branch --show-current)
done
