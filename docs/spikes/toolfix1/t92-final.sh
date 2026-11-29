#!/bin/bash
# t92-final.sh: frozen build, held-out once. Both ISOs, then 4B q4 all 382 (4 T82 chunks), the old subsets on the plain
# beta disk, 2B q8 all 382. One VM at a time under the shared lock (inside t92-iso.sh / t92-tune.sh / here).
cd ~/coding/ringzero-t92
build/t92-iso.sh fin-4b 4b q4 || exit 1
build/t92-iso.sh fin-2b 2b q8 || exit 1
build/t92-tune.sh f4 fin-4b 8G
flock ~/.ringzero-vm.lock build/t92-eval.sh ref-4b fin-4b 8G spike,inos,it; sleep 20
build/t92-tune.sh f2 fin-2b 6G
echo FINAL_DONE
