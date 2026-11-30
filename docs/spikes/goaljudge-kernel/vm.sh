#!/bin/bash
# vm.sh NAME MODEL MEM CMD...: boot build/t95-MODEL.iso headless on a copy of SEEDED_DISK (default build/t109-seeded.img),
# wait for the prompt, run CMD with $PORT set (the serial TCP port on 127.0.0.1), power the guest off. Serial log in
# build/t109/NAME/serial.log. T109 parity and RAM runs; the EVAL runs use tools/toolds2/run-eval.sh.
set -u
n=$1; m=$2; mem=$3; shift 3; export PORT=${PORT:-4611}
o=build/t109/$n; rm -rf $o; mkdir -p $o
d=$o/disk.img; cp ${SEEDED_DISK:-build/t109-seeded.img} $d
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m $mem -smp ${SMP:-8} -cdrom build/t95-$m.iso -boot d -no-reboot -display none \
  -chardev socket,id=ser0,host=127.0.0.1,port=$PORT,server=on,wait=off,logfile=$o/serial.log \
  -serial chardev:ser0 -monitor unix:$o/mon.sock,server,nowait \
  -drive file=$d,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 &
Q=$!
for i in $(seq 1 300); do grep -q 'ringzero\[' $o/serial.log 2>/dev/null && break; sleep 1; done
echo "prompt after ${i}s"
"$@"; rc=$?
echo quit | nc -U $o/mon.sock >/dev/null 2>&1 || kill $Q
wait $Q || true; rm -f $d
echo VM_DONE $n rc=$rc
