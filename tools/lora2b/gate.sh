#!/bin/bash
# gate.sh CKPT (T99, GPU host): merge a LoRA checkpoint into the 2B, run the M7 checks, export the q8 .asmbin.
#   T117, the shipped 4B q4: HF=Qwen3.5-4B Q="q4=mlp+mlp_down" EXP="--q4 mlp,mlp_down" SUF=q4_0mlp-v4 bash gate.sh CKPT
#   M7 gate of the deployed file: KLD/top-1 of the merged q8 against the BASE bf16 (and the bf16 merge alone: drift);
#   the usual M7 check against its own bf16 (quantization only); control: the stock q8 against the base bf16.
# Corpus: tools/q4_kld.py defaults (16 x 512 + 2 x 4096-token chunks) over the repo docs in ./rz and the stdlib.
set -eu
CK=$1; PY=${PY:-$HOME/fleet-work/rz/.venv/bin/python}
BASE=$(ls -d ~/.cache/huggingface/hub/models--Qwen--${HF:-Qwen3.5-2B}/snapshots/*)
M=merged-$(basename $CK)
Q=${Q:-q8}; EXP=${EXP:-}; SUF=${SUF:-q8_0-v3}
ls $M/*.safetensors > /dev/null 2>&1 || $PY merge.py --base $BASE --adapter $CK --out $M --check lora_val.jsonl
K="$PY rz/tools/q4_kld.py --dtype bf16 --device cuda --prose rz/docs"
$K --model-dir $BASE --plans "$Q" --work kld/base --out kld_base_${SUF}.json                         # control
$K --model-dir $M --ref-dir $BASE --plans "none;$Q" --work kld/vsbase --out kld_${M}_vs_base.json # gate vs base
$K --model-dir $M --plans "$Q" --work kld/own --out kld_${M}_own.json                             # quantization only
$PY rz/tools/export_weights.py --model-dir $M $EXP --out $M-$SUF.asmbin
sha256sum $M-$SUF.asmbin
rm -rf kld/base kld/vsbase kld/own
echo GATE_DONE
