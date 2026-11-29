#!/bin/bash
# t98-all.sh: the ISOs of A (the branch) and B (variant-b.diff), then the tooleval300 tune split on each, 4B q4 and 2B q8
cd ~/coding/ringzero-t98; G=docs/spikes/toolgram
$G/t98-iso.sh a-4b 4b q4 && $G/t98-iso.sh a-2b 2b q8 && $G/t98-iso.sh b-4b 4b q4 build/agent.b.rs && $G/t98-iso.sh b-2b 2b q8 build/agent.b.rs || { echo ALL_FAIL; exit 1; }
$G/t98-run.sh tune-a-4 build/a-4b.iso 8G t300 tune
$G/t98-run.sh tune-b-4 build/b-4b.iso 8G t300 tune
$G/t98-run.sh tune-a-2 build/a-2b.iso 6G t300 tune
$G/t98-run.sh tune-b-2 build/b-2b.iso 6G t300 tune
echo T98_TUNE_DONE
