#!/bin/bash
# t93-tune.sh TAG ISO MEM [SPLIT]: the 4 T82 chunks, one VM at a time under the shared lock; SPLIT empty = all items
cd ~/coding/ringzero-t93; tag=$1; iso=$2; mem=$3; sp=$4
for c in 0:96 96:192 192:288 288:382; do flock ~/.ringzero-vm.lock build/t93-eval.sh $tag-${c%:*} $iso $mem t300 $c $sp; sleep 20; done
echo ALL_DONE $tag
