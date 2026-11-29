#!/bin/bash
# t98-eval.sh NAME ISO MEM SET RANGE [SPLIT]: one chunk in a VM, the M45 protocol of T82 (SLOT=200, constrain on,
# confidence on, temperature 0), a fresh copy of the beta data disk with the set's fixtures, 120 s idle first.
# SET t300 = tooleval300 (SPLIT tune|heldout), ds2 = the T95 EVAL dev split. Run under the shared VM lock.
n=$1; iso=$2; mem=$3; set_=$4; rng=$5; split=$6; P=4598; cd ~/coding/ringzero-t98
need=$([ $mem = 8G ] && echo 10500 || echo 8500)
while :; do a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $a -gt $need ] && break; echo "waitmem $a"; sleep 60; done
o=build/t98/$n; rm -rf $o; mkdir -p $o
d=build/t98/disk-$n.img; cp --reflink=auto ~/coding/ringzero/build/beta/disk.img $d
if [ $set_ = t300 ]; then
  python3 tools/tooleval300.py fixtures $o/fx && mcopy -s -i $d $o/fx/* ::/
else
  python3 tools/toolds2/ds2eval.py fixtures $o/fx && mcopy -s -i $d $o/fx/* ::/ && mmd -i $d ::/notes/vuota
fi
systemd-run --user --scope -p CPUQuota=600% -p MemoryMax=$([ $mem = 8G ] && echo 9G || echo 7G) nice -n 10 \
  qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m $mem -smp 8 -cdrom $iso -boot d -no-reboot -display none \
  -chardev socket,id=ser0,host=127.0.0.1,port=$P,server=on,wait=off,logfile=$o/serial.log \
  -serial chardev:ser0 -monitor unix:$o/mon.sock,server,nowait \
  -drive file=$d,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 &
Q=$!
for i in $(seq 1 300); do grep -q 'ringzero\[' $o/serial.log 2>/dev/null && break; sleep 1; done
echo "prompt after ${i}s; idle 120 s"; sleep 120
if [ $set_ = t300 ]; then
  SLOT=200 SPLIT=$split T300=$rng python3 tools/tooleval.py 127.0.0.1 $P on $o/eval.json t300 > $o/tooleval.out 2>&1 || echo "tooleval rc $?"
else
  SLOT=200 DS2=docs/spikes/toolds2/eval_dev.jsonl T300=$rng FAST=0 python3 tools/tooleval.py 127.0.0.1 $P on $o/eval.json ds2 > $o/tooleval.out 2>&1 || echo "tooleval rc $?"
fi
echo quit | nc -U $o/mon.sock >/dev/null 2>&1 || kill $Q
wait $Q || true; rm -f $d
echo EVAL_DONE $n
