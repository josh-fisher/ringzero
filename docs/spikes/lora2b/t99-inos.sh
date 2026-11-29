#!/bin/bash
# t99-inos.sh (build box, fedora leased by T99): the LoRA 2B q8 in the OS, EVAL v2 dev fast and hand sets, plus the
# stock 2B q8 on the hand set (T97 ran the stock fast set on the same commit, 8G guests as T97). One VM at a time under the VM lock
# (run-all.sh takes it per chunk; the ISO build's manvec pass boots one too), each VM limited by systemd-run (10G: an 8G guest plus QEMU).
#   docs/spikes/lora2b/t99-inos.sh models/t99-lora2b-r3s300-q8_0-v3.asmbin   (run3 step 300, the M7-passing candidate)
set -eu
A=$1
L="systemd-run --user --scope -p CPUQuota=600% -p MemoryMax=10G nice -n 10"
if [ ! -f build/t95-2bl.iso ]; then
  flock ~/.ringzero-vm.lock $L make iso MODEL=$A EDITION="ringzero Qwen35@2b-lora-t99r3s300-Qwen3@0.6b (QweQwe)" GUEST_MEM=8G
  cp build/ringzero.iso build/t95-2bl.iso
fi
if [ ! -f build/t95-2b.iso ]; then
  flock ~/.ringzero-vm.lock $L make iso MODEL=2b QUANT=q8
  cp build/ringzero.iso build/t95-2b.iso
fi
for run in "2bl fast" "2bl hand" "2b hand"; do
  set -- $run
  $L tools/toolds2/run-all.sh $1 8G $2
done
echo T99_INOS_DONE
