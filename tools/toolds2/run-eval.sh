#!/bin/bash
# run-eval.sh NAME MODEL MEM FILE RANGE [FAST]: one chunk of the T95 EVAL in a VM, the M45 protocol of T82
# (SLOT=200, constrain on, confidence on, temperature 0, /clear per item, the eval persona seeded with /remember,
# a fresh copy of the beta data disk with the EVAL fixtures, 120 s idle at the prompt first). Run under the VM lock:
#   flock ~/.ringzero-vm.lock tools/toolds2/run-eval.sh 4b-test-0 4b 8G data/toolds2/eval_test.jsonl 0:190
# Needs build/t95-MODEL.iso (make iso MODEL=4b QUANT=q4 && cp build/ringzero.iso build/t95-4b.iso). FAST=1: fast subset.
# SMP=N (T109): guest cores (default 8; 6 on a host whose job cap is 600%).
# SEEDED_DISK=IMG (T109): copy IMG, already holding the fixtures, instead of seeding the beta disk with mtools.
set -u
n=$1; m=$2; mem=$3; file=$4; rng=$5; fast=${6:-0}; P=${PORT:-4598}
need=$([ $mem = 8G ] && echo 10500 || echo 8500)
while :; do a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $a -gt $need ] && break; echo "waitmem $a"; sleep 60; done
o=build/t95/$n; rm -rf $o; mkdir -p $o
d=build/t95/disk-$n.img
if [ -n "${SEEDED_DISK:-}" ]; then cp $SEEDED_DISK $d  # T109: a host without mtools gets the disk with the fixtures already on it
else cp --reflink=auto ${BETA_DISK:-build/beta/disk.img} $d
python3 tools/toolds2/ds2eval.py fixtures $o/fx && mcopy -s -i $d $o/fx/* ::/ && mmd -i $d ::/notes/vuota && mdir -/ -b -i $d ::/notes ::/home | head -30
fi
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m $mem -smp ${SMP:-8} -cdrom build/t95-$m.iso -boot d -no-reboot -display none \
  -chardev socket,id=ser0,host=127.0.0.1,port=$P,server=on,wait=off,logfile=$o/serial.log \
  -serial chardev:ser0 -monitor unix:$o/mon.sock,server,nowait \
  -drive file=$d,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 &
Q=$!
for i in $(seq 1 300); do grep -q 'ringzero\[' $o/serial.log 2>/dev/null && break; sleep 1; done
echo "prompt after ${i}s; idle 120 s"; sleep 120
SLOT=200 DS2=$file T300=$rng FAST=$fast python3 tools/tooleval.py 127.0.0.1 $P on $o/eval.json ds2 > $o/tooleval.out 2>&1 || echo "tooleval rc $?"
echo quit | nc -U $o/mon.sock >/dev/null 2>&1 || kill $Q
wait $Q || true; rm -f $d
echo EVAL_DONE $n
