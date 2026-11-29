#!/bin/bash
# Smoke test of the stage 0 EFI app on the build box: QEMU virt (cortex-a57, no dotprod either) + AAVMF UEFI,
# the app on a virtual FAT drive as EFI/BOOT/BOOTAA64.EFI, console on stdio. Lease the build box and take the VM lock
# first (agent rules). Prints the app's lines and exits after 40 s.
#   bash qemu_hello.sh path/to/rz-hello-aa64.efi
set -eu
efi=$(realpath "$1")
d=$(mktemp -d)
mkdir -p "$d/esp/EFI/BOOT"
cp "$efi" "$d/esp/EFI/BOOT/BOOTAA64.EFI"
cp /usr/share/AAVMF/AAVMF_VARS.fd "$d/vars.fd"
(sleep 30; printf 'q') | timeout 40 flock ~/.ringzero-vm.lock \
  systemd-run --user --scope -q -p CPUQuota=200% -p MemoryMax=1G nice -n 10 \
  qemu-system-aarch64 -M virt -cpu cortex-a57 -m 512 -nographic -no-reboot \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/AAVMF/AAVMF_CODE.fd \
    -drive if=pflash,format=raw,file="$d/vars.fd" \
    -drive format=raw,file=fat:rw:"$d/esp" 2>&1 | tr -d '\r' | grep -a -E 'ringzero|firmware:|cpu:|dotprod|timer:|memory map|config table|press any' || true
rm -rf "$d"
