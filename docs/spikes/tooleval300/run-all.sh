#!/bin/bash
# every run one VM at a time, the shared lock held per VM
cd ~/coding/ringzero-t82
run() { flock ~/.ringzero-vm.lock build/t82-eval.sh "$@"; sleep 20; }
run ref-4b 4b 8G spike,inos,it
for c in 0:96 96:192 192:288 288:382; do run 4b-${c%:*} 4b 8G t300 $c; done
for c in 0:96 96:192 192:288 288:382; do run 2b-${c%:*} 2b 6G t300 $c; done
echo ALL_DONE
