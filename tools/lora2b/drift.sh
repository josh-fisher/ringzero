#!/bin/bash
# drift.sh CKPT...: merged bf16 of each checkpoint against the base bf16 (plan none), the M7 corpus of gate.sh
set -eu; PY=${PY:-$HOME/fleet-work/rz/.venv/bin/python}; BASE=$(ls -d ~/.cache/huggingface/hub/models--Qwen--${HF:-Qwen3.5-2B}/snapshots/*)
for CK in "$@"; do M=merged-$(basename $CK)
  rm -rf $M; $PY merge.py --base $BASE --adapter $CK --out $M
  $PY rz/tools/q4_kld.py --dtype bf16 --device cuda --prose rz/docs --model-dir $M --ref-dir $BASE --plans none --work kld/vsbase --out kld_${M}_vs_base.json
  rm -rf $M; done
rm -rf kld; echo DRIFT_DONE
