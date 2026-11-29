#!/bin/bash
# gate.sh CKPT (T99, GPU host): merge a LoRA checkpoint into the 2B, run the M7 checks, export the q8 .asmbin.
#   M7 gate of the deployed file: KLD/top-1 of the merged q8 against the BASE bf16 (and the bf16 merge alone: drift);
#   the usual M7 check against its own bf16 (quantization only); control: the stock q8 against the base bf16.
# Corpus: tools/q4_kld.py defaults (16 x 512 + 2 x 4096-token chunks) over the repo docs in ./rz and the stdlib.
set -eu
CK=$1; PY=${PY:-$HOME/fleet-work/rz/.venv/bin/python}
BASE=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/*)
M=merged-$(basename $CK)
[ -s $M/model.safetensors-00001-of-00001.safetensors ] || $PY merge.py --base $BASE --adapter $CK --out $M --check lora_val.jsonl
K="$PY rz/tools/q4_kld.py --dtype bf16 --device cuda --prose rz/docs"
$K --model-dir $BASE --plans "q8" --work kld/base --out kld_base_q8.json                         # control
$K --model-dir $M --ref-dir $BASE --plans "none;q8" --work kld/vsbase --out kld_${M}_vs_base.json # gate vs base
$K --model-dir $M --plans "q8" --work kld/own --out kld_${M}_own.json                             # quantization only
$PY rz/tools/export_weights.py --model-dir $M --out $M-q8_0-v3.asmbin
sha256sum $M-q8_0-v3.asmbin
rm -rf kld/base kld/vsbase kld/own
echo GATE_DONE
