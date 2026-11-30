#!/bin/bash
# run-all.sh MODEL MEM SET [CHUNK]: every chunk of one EVAL set on one model, one VM at a time under the shared VM lock.
#   SET = fast (the fast subset of dev), hand (the hand-written items of dev), dev, test (the sealed split: only for an acceptance run), full (dev + test)
#   tools/toolds2/run-all.sh 4b 8G fast        (TAG=x: run folders MODEL-SET-x-A, T109)    then: python3 tools/toolds2/ds2eval.py report OUT.json build/t95/4b-fast-*/eval.json
set -u
m=$1; mem=$2; set_=$3; chunk=${4:-200}; D=docs/spikes/toolds2
case $set_ in
  fast) files=$D/eval_dev.jsonl; fast=1 ;;
  dev) files=$D/eval_dev.jsonl; fast=0 ;;
  hand) files=$D/eval_dev.jsonl; fast=hand ;;
  test) files=$D/eval_test.jsonl; fast=0 ;;
  full) files=$D/eval_dev.jsonl,$D/eval_test.jsonl; fast=0 ;;
  *) echo "set: fast|hand|dev|test|full"; exit 2 ;;
esac
(cd $D && sha256sum -c --quiet SHA256SUMS) || exit 1  # run from the data dir: names in SHA256SUMS are bare, and a missing file must fail
n=$(python3 -c "import sys; sys.path.insert(0, 'tools/toolds2'); import ds2eval as E; print(len(E.items('$files'.split(','), fast='hand' if '$fast' == 'hand' else '$fast' == '1')))")
for ((a = 0; a < n; a += chunk)); do
  flock ~/.ringzero-vm.lock tools/toolds2/run-eval.sh $m-$set_${TAG:+-$TAG}-$a $m $mem $files $a:$((a + chunk)) $fast
  sleep 20
done
echo ALL_DONE $m $set_ $n items
