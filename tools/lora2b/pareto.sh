#!/bin/bash
# pareto.sh CKPT... (T99, GPU host): per checkpoint, the general drift (merged bf16 vs base bf16 on the M7 corpus
# settings, tools/q4_kld.py plan none) and the offline first-call proxy (hfeval.py, dev fast + dev hand).
# Out: pareto/<run>-<ckpt>.kld.json and pareto/<run>-<ckpt>.hf.jsonl. Resumable: done checkpoints are skipped.
set -eu; PY=${PY:-$HOME/fleet-work/rz/.venv/bin/python}; BASE=$(ls -d ~/.cache/huggingface/hub/models--Qwen--${HF:-Qwen3.5-2B}/snapshots/*)
mkdir -p pareto
for CK in "$@"; do T=$(echo $CK | tr / -); M=merged-tmp
  [ -s pareto/$T.kld.json ] && [ $(wc -l < pareto/$T.hf.jsonl 2>/dev/null || echo 0) -ge 512 ] && continue
  rm -rf $M; $PY merge.py --base $BASE --adapter $CK --out $M
  [ -s pareto/$T.kld.json ] || $PY rz/tools/q4_kld.py --dtype bf16 --device cuda --prose rz/docs --model-dir $M --ref-dir $BASE \
      --plans none --work kld/vsbase --out pareto/$T.kld.json
  $PY hfeval.py run --model-dir $M hf_in.jsonl pareto/$T.hf.jsonl
  rm -rf $M kld; echo "PARETO_CKPT $T"
done
echo PARETO_DONE
