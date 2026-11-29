#!/bin/bash
# t98-boot.sh TAG: boot tests of TAG-4b and TAG-2b (UEFI with rztest on a beta disk copy, BIOS plain), one VM at a time
cd ~/coding/ringzero-t98; t=$1
for m in 4b:8G 2b:6G; do i=${m%:*}; mem=${m#*:}
  d=build/t98/boot-disk.img; cp --reflink=auto ~/coding/ringzero/build/beta/disk.img $d
  MEM=$mem DISK=$d flock ~/.ringzero-vm.lock python3 tools/boottest.py build/$t-$i.iso uefi build/t98/boot-$i-uefi 8 '!run rztest check A "B C"'
  sleep 10; MEM=$mem flock ~/.ringzero-vm.lock python3 tools/boottest.py build/$t-$i.iso bios build/t98/boot-$i-bios 8; sleep 10; rm -f $d
done
echo BOOT_DONE
