#!/bin/bash
# t98-iso.sh TAG MODEL QUANT [AGENT_RS]: make iso under the shared VM lock (the manvec pass boots a VM), copied to
# build/TAG.iso; AGENT_RS = an agent.rs variant built in place of the branch's (restored after)
cd ~/coding/ringzero-t98; tag=$1; mkdir -p build/t98
[ -n "$4" ] && cp kernel/src/agent.rs build/agent.orig.rs && cp $4 kernel/src/agent.rs
flock ~/.ringzero-vm.lock systemd-run --user --scope -p CPUQuota=600% -p MemoryMax=10G nice -n 10 make iso MODEL=$2 QUANT=$3 > build/t98/iso-$tag.log 2>&1 && cp --reflink=auto build/ringzero.iso build/$tag.iso && echo ISO_OK $tag || { echo ISO_FAIL $tag; tail -15 build/t98/iso-$tag.log; }
[ -n "$4" ] && cp build/agent.orig.rs kernel/src/agent.rs
grep -ao 'system prompt + 18 tools = [0-9]* tokens' build/t98/iso-$tag.log | tail -1
