#!/bin/bash
# early.sh RUN STEP... (T111, GPU host): drift.sh on each checkpoint of RUN in the order given, stop at the first one
# outside the M7 gate (merged bf16 vs base bf16: KLD mean <= 0.04 and top-1 >= 92%). Prints one GATE line per checkpoint.
set -eu; KMAX=${KMAX:-0.04}; T1MIN=${T1MIN:-0.92}  # T117: the 4B gate is set per run (docs/research/LORA_4B.md)
R=$1; shift
for S in "$@"; do
  bash drift.sh $R/ckpt-$S > /dev/null
  F=kld_merged-ckpt-${S}_vs_base.json; mv $F ${R}_$F
  L=$(python3 -c "import json; a=json.load(open('${R}_$F'))['results']['none']['all']; ok=a['kld_mean']<=$KMAX and a['top1']>=$T1MIN
print(f\"GATE $R ckpt-$S kld {a['kld_mean']:.4f} top1 {a['top1']:.4f} ppl {a['ppl_q']:.3f} n {a['n']} {'pass' if ok else 'fail'}\")")
  echo "$L"
  case "$L" in *fail) break ;; esac
done
echo EARLY_DONE
