#!/bin/bash
# t93-final.sh: frozen v2 ISOs, held-out (second look). 4B q4 all 382 (4 T82 chunks), the old subsets on the plain
# beta disk, 2B q8 all 382. One VM at a time under the shared lock (inside t93-tune.sh / here).
cd ~/coding/ringzero-t93
build/t93-tune.sh f4 v2-4b 8G
flock ~/.ringzero-vm.lock build/t93-eval.sh ref-4b v2-4b 8G spike,inos,it; sleep 20
build/t93-tune.sh f2 v2-2b 6G
echo FINAL_DONE
