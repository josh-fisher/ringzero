#!/bin/bash
# parity_run.sh MODEL: one VM: boot log lines of the judge, RAM, /proc/judge, then /judge -v on the parity states.
set -u
m=$1; D=docs/spikes/goaljudge-kernel; o=build/t109/parity-$m
docs/spikes/goaljudge-kernel/vm.sh parity-$m $m 8G bash -c "python3 $D/parity.py cmds 127.0.0.1 \$PORT '!cat /proc/meminfo' '!mem' '!cat /proc/judge' '!set judge on' 'elenca i file in /notes' 'Show me /notes/film.txt and then delete nothing' '!cat /proc/judge' > $o.cmds.txt; python3 $D/parity.py vm 127.0.0.1 \$PORT $D/parity_states.jsonl $D/parity_vm_$m.jsonl"
grep -a -E "judge|mem: |selftest|SELFTEST|snapshot pool|PASS|FAIL" $o/serial.log | head -60 > $o.boot.txt
