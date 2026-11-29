#!/bin/bash
# run-all.sh MODEL MEM SET [CHUNK]: every chunk of one EVAL set on one model, one VM at a time under the shared VM lock.
#   SET = fast (the 400-item fast subset of dev), dev, test (the sealed split: only for an acceptance run), full (dev + test)
#   tools/toolds2/run-all.sh 4b 8G fast        then: python3 tools/toolds2/ds2eval.py report OUT.json build/t95/4b-fast-*/eval.json
set -u
m=$1; mem=$2; set_=$3; chunk=${4:-200}; D=docs/spikes/toolds2
case $set_ in
  fast) files=$D/eval_dev.jsonl; fast=1 ;;
  dev) files=$D/eval_dev.jsonl; fast=0 ;;
  test) files=$D/eval_test.jsonl; fast=0 ;;
  full) files=$D/eval_dev.jsonl,$D/eval_test.jsonl; fast=0 ;;
  *) echo "set: fast|dev|test|full"; exit 2 ;;
esac
sha256sum -c $D/SHA256SUMS --ignore-missing || exit 1  # the sealed split must be the committed one
n=$(python3 -c "import sys; sys.path.insert(0, 'tools/toolds2'); import ds2eval as E; print(len(E.items('$files'.split(','), fast=$fast == 1)))")
for ((a = 0; a < n; a += chunk)); do
  flock ~/.ringzero-vm.lock tools/toolds2/run-eval.sh $m-$set_-$a $m $mem $files $a:$((a + chunk)) $fast
  sleep 20
done
echo ALL_DONE $m $set_ $n items
