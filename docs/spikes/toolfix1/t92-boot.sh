#!/bin/bash
# t92-boot.sh: boot tests of both frozen ISOs (UEFI with rztest on a beta disk copy, BIOS plain), one VM at a time
cd ~/coding/ringzero-t92
for m in 4b:8G 2b:6G; do i=${m%:*}; mem=${m#*:}
  d=build/t92/boot-disk.img; cp --reflink=auto ~/coding/ringzero/build/beta/disk.img $d
  MEM=$mem DISK=$d flock ~/.ringzero-vm.lock python3 tools/boottest.py build/fin-$i.iso uefi build/t92/boot-$i-uefi 8 '!run rztest check A "B C"'
  sleep 10; MEM=$mem flock ~/.ringzero-vm.lock python3 tools/boottest.py build/fin-$i.iso bios build/t92/boot-$i-bios 8; sleep 10; rm -f $d
done
echo BOOT_DONE
