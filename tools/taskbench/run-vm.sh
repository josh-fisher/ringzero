#!/bin/bash
# run-vm.sh NAME ISO MEM RANGE: one chunk of the T125 TASKBENCH (HELD-OUT, see tasks.py) in a VM, the protocol of
# tools/toolds2/run-eval.sh (a fresh copy of the seeded data disk with the EVAL v2 fixtures, 120 s idle at the prompt
# first, SMP guest cores, default 6). Run under the VM lock:
#   SEEDED_DISK=build/seeded.img flock ~/.ringzero-vm.lock tools/taskbench/run-vm.sh 2bs-0 build/tb-2bs.iso 8G 0:60
set -u
n=$1; iso=$2; mem=$3; rng=$4; P=${PORT:-4598}
need=$([ $mem = 8G ] && echo 10500 || echo 8500)
while :; do a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $a -gt $need ] && break; echo "waitmem $a"; sleep 60; done
o=build/taskbench/$n; rm -rf $o; mkdir -p $o
d=build/taskbench/disk-$n.img
cp ${SEEDED_DISK:-build/seeded.img} $d
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m $mem -smp ${SMP:-6} -cdrom $iso -boot d -no-reboot -display none \
  -chardev socket,id=ser0,host=127.0.0.1,port=$P,server=on,wait=off,logfile=$o/serial.log \
  -serial chardev:ser0 -monitor unix:$o/mon.sock,server,nowait \
  -drive file=$d,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 &
Q=$!
for i in $(seq 1 300); do grep -q 'ringzero\[' $o/serial.log 2>/dev/null && break; sleep 1; done
echo "prompt after ${i}s; idle 120 s"; sleep 120
python3 tools/taskbench/tbrun.py 127.0.0.1 $P $o/tb.json $rng > $o/tb.out 2>&1 || echo "tbrun rc $?"
echo quit | nc -U $o/mon.sock >/dev/null 2>&1 || kill $Q
wait $Q || true; rm -f $d
echo TB_DONE $n
