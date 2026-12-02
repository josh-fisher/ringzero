#!/bin/bash
# run-all.sh ARM ISO [CHUNK]: every run of the T125 TASKBENCH (HELD-OUT) on one ISO, one VM per chunk under the VM lock
#   SEEDED_DISK=build/seeded.img tools/taskbench/run-all.sh 2bs build/tb-2bs.iso 60
set -u
arm=$1; iso=$2; chunk=${3:-60}
n=$(python3 -c "import sys; sys.path.insert(0, 'tools/taskbench'); import tasks; print(len(tasks.runs()))")
for ((a = 0; a < n; a += chunk)); do
  flock ~/.ringzero-vm.lock tools/taskbench/run-vm.sh $arm-$a $iso 8G $a:$((a + chunk))
  sleep 20
done
echo TB_ALL_DONE $arm $n runs
