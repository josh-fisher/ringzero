#!/bin/bash
# t117-inos.sh TAG SET [MODEL.asmbin] (build box or the second VM host, leased by T117): EVAL v2 dev SET (fast|hand) on
# the 4B q4 ISO of main. Without MODEL: the stock ISO build/t95-4b.iso. With MODEL: a copy of that ISO whose
# boot/model.asmbin extent is overwritten in place by MODEL (same size, checked by hash), so the kernel, embedder,
# judge and manual vectors stay byte-identical to the stock runs (T111's protocol). One VM at a time under the VM lock
# (run-all.sh takes it per chunk); each VM limited by systemd-run (10G: an 8G guest plus QEMU).
#   make iso MODEL=4b QUANT=q4 && cp build/ringzero.iso build/t95-4b.iso          (once, stock)
#   docs/spikes/lora4b/t117-inos.sh 4b fast; docs/spikes/lora4b/t117-inos.sh 4bs fast models/t117-...asmbin
set -eu
T=$1; S=$2; A=${3:-}
L="systemd-run --user --scope -p CPUQuota=${CPUQ:-600%} -p MemoryMax=10G nice -n 10"
if [ -n "$A" ] && [ ! -f build/t95-$T.iso ]; then
  cp build/t95-4b.iso build/t95-$T.iso.tmp
  python3 - build/t95-$T.iso.tmp models/qwen35-4b-q4_0mlp-v4.asmbin "$A" <<'EOF'
import hashlib, mmap, os, sys
iso, old, new = sys.argv[1:]
n = os.path.getsize(old)
assert os.path.getsize(new) == n, "the new model must have the stock file's size"
def h(read):
    d = hashlib.sha256()
    for o in range(0, n, 1 << 26):
        d.update(read(o, min(n, o + (1 << 26))))
    return d.hexdigest()
fo, fn = open(old, "rb"), open(new, "rb")
ho = h(lambda a, b: (fo.seek(a), fo.read(b - a))[1])
hn = h(lambda a, b: (fn.seek(a), fn.read(b - a))[1])
with open(iso, "r+b") as f:
    m = mmap.mmap(f.fileno(), 0)
    fo.seek(0); head = fo.read(1 << 20)
    i = m.find(head)
    assert i >= 0 and m.find(head, i + 1) < 0, "stock model not found once in the ISO"
    assert h(lambda a, b: m[i + a:i + b]) == ho, "ISO extent differs from the stock model"
    for o in range(0, n, 1 << 26):
        fn.seek(o); m[i + o:i + min(n, o + (1 << 26))] = fn.read(min(n, o + (1 << 26)) - o)
    m.flush()
    assert h(lambda a, b: m[i + a:i + b]) == hn
print(f"model extent at byte {i}: {ho[:16]} -> {hn[:16]}")
EOF
  mv build/t95-$T.iso.tmp build/t95-$T.iso
fi
$L tools/toolds2/run-all.sh $T 8G $S
echo T117_INOS_DONE $T $S
