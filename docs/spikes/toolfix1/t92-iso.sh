#!/bin/bash
# t92-iso.sh TAG MODEL QUANT: make iso under the shared VM lock (the manvec pass boots a VM), copied to build/TAG.iso
cd ~/coding/ringzero-t92; tag=$1
while :; do a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $a -gt 10500 ] && break; echo "waitmem $a"; sleep 60; done
flock ~/.ringzero-vm.lock make iso MODEL=$2 QUANT=$3 > build/t92/iso-$tag.log 2>&1 && cp --reflink=auto build/ringzero.iso build/$tag.iso && echo ISO_OK $tag || { echo ISO_FAIL $tag; tail -15 build/t92/iso-$tag.log; }
