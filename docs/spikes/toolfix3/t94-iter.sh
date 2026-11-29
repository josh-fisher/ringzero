#!/bin/bash
# t94-iter.sh TAG: both ISOs of the current tree (4B q4, 2B q8), then the tune split on each, one VM at a time
cd ~/coding/ringzero-t94; t=$1
build/t94-iso.sh $t-4b 4b q4 || exit 1
build/t94-iso.sh $t-2b 2b q8 || exit 1
build/t94-tune.sh $t-4 $t-4b 8G tune
build/t94-tune.sh $t-2 $t-2b 6G tune
echo ITER_DONE $t
