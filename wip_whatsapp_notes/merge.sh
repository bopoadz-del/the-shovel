#!/bin/bash
# merge.sh <pr> <full sha> <grade comment id>: waits for the checks of that head, merges only on green + GRADE PASS
R=repos/bopoadz-del/the-shovel; P=$1; H=$2; C=$3
[ "$(gh api $R/issues/comments/$C --jq '.body|split("\n")[0]' | tr -d '\r')" = "GRADE PASS $H" ] || { echo "no GRADE PASS on $H"; exit 1; }
while :; do L=$(gh api "$R/commits/$H/check-runs?per_page=100" --jq '.check_runs[]|"\(.conclusion//.status)|\(.name)"') || { sleep 30; continue; }
 echo "$L" | grep -qE "^(failure|timed_out|action_required|startup_failure)" && { echo RED; echo "$L" | grep -E "^(failure|timed|action|startup)"; exit 1; }
 echo "$L" | grep -qE "^(in_progress|queued|waiting|pending)" || break; sleep 40; done
echo "$L" | while IFS='|' read s n; do [ "$s" = cancelled ] && { echo "$L" | grep -qx "success|$n" || echo "ONLY CANCELLED: $n"; }; done | grep . && exit 1
[ "$(gh api $R/pulls/$P --jq '.head.sha+" "+.base.ref')" = "$H work/whatsapp" ] || { echo "head or base moved"; exit 1; }
gh api -X PUT $R/pulls/$P/merge -f sha=$H -f merge_method=merge --jq '"MERGED \(.merged) \(.sha)"'
