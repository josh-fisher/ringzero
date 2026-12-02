#!/bin/bash
# T129 arm.sh ED ARM SET: every 200-item chunk of SET (fast|hand|pos) for edition ED (2b|4b), ARM 0 (plain seeded
# disk) or 3 (the same disk with the three manifests), one VM at a time under the shared VM lock.
set -u; ed=$1; arm=$2; set_=$3; D=docs/spikes/toolds2
(cd $D && sha256sum -c --quiet SHA256SUMS) || exit 1
case $set_ in fast) f=$D/eval_dev.jsonl; fa=1 ;; hand) f=$D/eval_dev.jsonl; fa=hand ;; pos) f=docs/research/pr1eval/positive.jsonl; fa=0 ;; esac
disk=build/seeded-$arm.img; [ $arm = 0 ] || disk=build/seeded-3.img
n=$(python3 -c "import sys; sys.path.insert(0, 'tools/toolds2'); import ds2eval as E; print(len(E.items(['$f'], fast='hand' if '$fa' == 'hand' else '$fa' == '1')))")
for ((a = 0; a < n; a += 200)); do
  flock ~/.ringzero-vm.lock docs/research/pr1eval/run.sh $ed-$set_-m$arm-$a build/pr1-$ed.iso $disk $f $a:$((a + 200)) $fa
  sleep 10
done
echo ARM_DONE $ed $arm $set_ $n
