#!/bin/bash
# T129 run.sh NAME ISO DISK FILE RANGE FAST: one chunk of EVAL v2 (tools/toolds2/run-eval.sh's protocol, SEEDED_DISK
# form) on a given ISO and a given seeded disk; also logs the boot time, the manifest lines and /ctx. Run from a
# checkout of main on the VM host, under the VM lock.
set -u
n=$1; iso=$2; disk=$3; file=$4; rng=$5; fast=${6:-0}; P=${PORT:-4598}
while :; do a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $a -gt 10500 ] && break; echo "waitmem $a"; sleep 60; done
o=build/t95/$n; rm -rf $o; mkdir -p $o; d=build/t95/disk-$n.img
cp $disk $d
t0=$(date +%s.%N)
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m 8G -smp ${SMP:-6} -cdrom $iso -boot d -no-reboot -display none \
  -chardev socket,id=ser0,host=127.0.0.1,port=$P,server=on,wait=off,logfile=$o/serial.log \
  -serial chardev:ser0 -monitor unix:$o/mon.sock,server,nowait \
  -drive file=$d,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 &
Q=$!
for i in $(seq 1 3000); do grep -q 'ringzero\[' $o/serial.log 2>/dev/null && break; sleep 0.1; done
echo "boot_s $(python3 -c "import time; print(round(time.time() - $t0, 1))")" | tee $o/boot.txt
grep -a 'tools: ' $o/serial.log | tee -a $o/boot.txt
echo "idle 120 s"; sleep 120
python3 docs/research/pr1eval/ctxprobe.py 127.0.0.1 $P > $o/ctx.txt 2>&1
SLOT=200 DS2=$file T300=$rng FAST=$fast python3 tools/tooleval.py 127.0.0.1 $P on $o/eval.json ds2 > $o/tooleval.out 2>&1 || echo "tooleval rc $?"
echo quit | nc -U $o/mon.sock >/dev/null 2>&1 || kill $Q
wait $Q || true; rm -f $d
echo EVAL_DONE $n
