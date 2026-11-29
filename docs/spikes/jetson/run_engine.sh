#!/bin/sh
# T104: the arm/ engine on a Jetson Xavier NX (Linux userspace). Run from the arm/ directory on the board.
#   sh run_engine.sh MODEL M7_IDS SHORT_IDS [THREADS...]
# 1. builds both variants (the dotprod one only to show it dies with SIGILL on Carmel)
# 2. kernel exactness (test_matmul, sdot emulated), 12 hashes
# 3. M7 parity: logits of every prompt position, sha256 to compare with the x86 reference
# 4. prefill (token by token) and greedy decode tok/s per thread count
set -u
M=$1; IDS=$2; SHORT=$3; shift 3
THREADS=${*:-1 2 4 6}
grep -m1 Features /proc/cpuinfo
make CC=gcc >/dev/null && make CC=gcc NODOT=1 >/dev/null || exit 1
./build/test_matmul >/dev/null 2>&1; echo "dotprod build: exit $? (132 = SIGILL expected on a core without sdot)"
./build-nodot/test_matmul | tail -1
free -m | sed -n 2p
echo "== M7 parity: $M on $(basename "$IDS")"
./build-nodot/rzfwd "$M" "$IDS" -t 6 -o /dev/stdout | sha256sum
for t in $THREADS; do
  echo "== threads $t"
  ./build-nodot/rzfwd "$M" "$SHORT" -t "$t" -g 65 2>&1 >/dev/null | grep -E "prompt|decode"
done
