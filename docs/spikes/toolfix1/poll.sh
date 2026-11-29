#!/bin/bash
# poll.sh PATTERN FILE [MAX_S]: wait until FILE has PATTERN (or MAX_S, default 540 s), then show the tails
f=$2; m=${3:-540}; t=0
until grep -q "$1" $f 2>/dev/null || [ $t -ge $m ]; do sleep 20; t=$((t+20)); done
cd ~/coding/ringzero-t92/build/t92; tail -2 $f; ls -t | head -3; free -m | sed -n 2p
