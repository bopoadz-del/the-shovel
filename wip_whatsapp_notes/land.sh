#!/bin/bash
# land.sh <worktree> <body> <title> <bp log>: push once and open the pull request
set -e; cd "$1"; R=bopoadz-del/the-shovel; BR=$(git branch --show-current)
test -z "$(git status --porcelain)"
! grep -q '@@' "$2"
git push -q -u origin HEAD
gh api repos/$R/pulls -f title="$3" -f head="$BR" -f base=work/whatsapp -F body=@"$2" --jq '"#\(.number) \(.head.sha) \(.html_url)"'
