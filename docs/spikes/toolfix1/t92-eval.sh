#!/bin/bash
# t82-eval.sh NAME MODEL MEM SETS [T300 range]: M45 protocol (SLOT=200, constrain on, confidence on, temp 0), a fresh
# copy of the beta data disk (plus the tooleval300 fixtures for t300), 120 s idle at the prompt first. Run under the lock.
n=$1; m=$2; mem=$3; sets=$4; rng=$5; split=$6; P=4598; cd ~/coding/ringzero-t92
need=$([ $mem = 8G ] && echo 10500 || echo 8500)
while :; do a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $a -gt $need ] && break; echo "waitmem $a"; sleep 60; done
o=build/t92/$n; rm -rf $o; mkdir -p $o; free -m | sed -n 2p
d=build/t92/disk-$n.img; cp --reflink=auto ~/coding/ringzero/build/beta/disk.img $d
if [ -n "$rng" ]; then rm -rf $o/fx; python3 tools/tooleval300.py fixtures $o/fx && mcopy -s -i $d $o/fx/* ::/ && mdir -/ -b -i $d ::/notes ::/home | head -20; fi
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m $mem -smp 8 -cdrom build/$m.iso -boot d -no-reboot -display none \
  -chardev socket,id=ser0,host=127.0.0.1,port=$P,server=on,wait=off,logfile=$o/serial.log \
  -serial chardev:ser0 -monitor unix:$o/mon.sock,server,nowait \
  -drive file=$d,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 &
Q=$!; echo "qemu pid $Q"
for i in $(seq 1 300); do grep -q 'ringzero\[' $o/serial.log 2>/dev/null && break; sleep 1; done
echo "prompt after ${i}s; idle 120 s"; sleep 120
SLOT=200 SPLIT=$split T300=$rng python3 tools/tooleval.py 127.0.0.1 $P on $o/eval.json $sets > $o/tooleval.out 2>&1 || echo "tooleval rc $?"
echo quit | nc -U $o/mon.sock >/dev/null 2>&1 || kill $Q
wait $Q || true; rm -f $d; free -m | sed -n 2p
echo EVAL_DONE $n
