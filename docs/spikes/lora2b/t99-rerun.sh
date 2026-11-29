#!/bin/bash
# t99-rerun.sh (build box, after t99-inos.sh): chunk 0 of the LoRA fast run again, without the item that crashed the
# kernel (fast index 142, ds2-0534 "leggi 16 byte da /dev/random": the binary output of head on /dev/urandom, then an
# unfinished write_file call, then a #PF; tooleval only writes its results at the end, so the chunk's results were lost).
# That item is scored as a failure by hand.
set -eu
L="systemd-run --user --scope -p CPUQuota=600% -p MemoryMax=10G nice -n 10"
D=docs/spikes/toolds2/eval_dev.jsonl
flock ~/.ringzero-vm.lock $L tools/toolds2/run-eval.sh 2bl-fast-0a 2bl 8G $D 0:142 1
sleep 20
flock ~/.ringzero-vm.lock $L tools/toolds2/run-eval.sh 2bl-fast-0b 2bl 8G $D 143:200 1
echo T99_RERUN_DONE
