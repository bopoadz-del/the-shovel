#!/bin/bash
# parts.sh: the WhatsApp, timed and site-log tests of every later part in its own tree; site3 in both profiles
S=/tmp/claude-0/s/227662069298/scratchpad; export S PATH=/home/user/the-shovel/.venv/bin:$PATH OMP_THREAD_LIMIT=1 ENV=testing RAG_EMBEDDING_MODEL=fake
one(){ w=$1; prof=$2; half=$3; cd $S/$w; [ $prof = v ] && export CEREBRUM_VIRGIN=true || export CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction
 T=$(ls tests/test_*.py | grep -E "whatsapp|phone|site_log|timed|what_was_sent|interrupt|deliver" | awk "NR%2==$half"); D=$(mktemp -d -p $S)
 DATA_DIR=$D python -m pytest -q -p no:cacheprovider --tb=short $T 2>&1 | tee $S/order/logs/full_${w}_$prof$half.txt | grep -E "^FAILED|^ERROR| passed| failed" | sed "s/^/$w $prof$half $(git rev-parse --short HEAD) /"; rm -rf $D; }
export -f one
{ for p in v c; do for h in 0 1; do echo site3 $p $h; done; done; for w in cut5 cut6 cut7 cut8a cut8 cut9 cut10 cut11 cut12 site1 site2; do for h in 0 1; do echo $w v $h; done; done; } | xargs -P 3 -L 1 bash -c 'one $0 $1 $2'
echo ALL DONE
