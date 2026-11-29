#!/bin/bash
# t98-run.sh TAG ISO MEM SET [SPLIT]: every chunk of a set, one VM at a time under the shared VM lock.
#   t300 tune: the 4 T82 chunks with SPLIT=tune; ds2: the 745 dev items in chunks of 200 (the sealed test is never run)
cd ~/coding/ringzero-t98; tag=$1; iso=$2; mem=$3; set_=$4; sp=$5
if [ $set_ = t300 ]; then cs="0:96 96:192 192:288 288:382"; else cs="0:200 200:400 400:600 600:745"; fi
for c in $cs; do flock ~/.ringzero-vm.lock docs/spikes/toolgram/t98-eval.sh $tag-${c%:*} $iso $mem $set_ $c $sp; sleep 20; done
echo ALL_DONE $tag
