#!/bin/bash
# T75 eval job for a GPU host (fleet run --gpu --sync DIR): gate.py on the GPU, then memeval.py in fp32 on the CPU
# (the T69 reference path) for the base and the fine-tune, on T69 and on the style-shift set. Arg: the checkpoint.
set -e
P=${PY:-~/fleet-work/rz/.venv/bin/python}  # the venv with torch, transformers, peft
CK=${1:-ckpt/embft-v2}
O=work/eval; mkdir -p $O work/pub
test -f work/pub/dev-v1.1.json || curl -sL -o work/pub/dev-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
test -f work/pub/SQuAD_it-test.json.gz || curl -sL -o work/pub/SQuAD_it-test.json.gz https://github.com/crux82/squad-it/raw/master/SQuAD_it-test.json.gz
sha256sum work/pub/* > $O/pub.sha256
$P tools/embft/gate.py --ft $CK --out $O/gate.json --squad-en work/pub/dev-v1.1.json --squad-it work/pub/SQuAD_it-test.json.gz 2>&1 | grep -v -i warn | tail -40 || true
SS=docs/spikes/embft/v2/style_shift.json
CFG="docs/spikes/memab/config.json docs/spikes/memab/ctx.json"
for m in base ft; do
  E=Qwen/Qwen3-Embedding-0.6B; [ $m = ft ] && E=$CK
  $P tools/memeval.py --embedder $E embed $O/vec_t69_$m.json 2>&1 | tail -2
  $P tools/memeval.py ported $O/vec_t69_$m.json $CFG $O/t69_$m.json | grep answerable
  $P tools/memeval.py --queries $SS --embedder $E embed $O/vec_ss_$m.json 2>&1 | tail -2
  $P tools/memeval.py --queries $SS ported $O/vec_ss_$m.json $CFG $O/ss_$m.json | grep answerable
done
