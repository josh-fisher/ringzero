#!/bin/bash
# eval_run.sh MODEL on|off: EVAL v2 fast (M45 protocol, tools/toolds2/run-all.sh) with the goal judge on or off, run
# folders build/t95/MODEL-fast-on|off-A. A VM host without mtools: the fixtures come on SEEDED_DISK.
set -u
TAG=$2 JUDGE=$2 SEEDED_DISK=${SEEDED_DISK:-build/t109-seeded.img} tools/toolds2/run-all.sh $1 8G fast
