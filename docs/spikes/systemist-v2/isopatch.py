#!/usr/bin/env python3
"""T122: isopatch.py BASE.iso OUT.iso OLD.asmbin NEW.asmbin: copy BASE to OUT and overwrite the boot/model.asmbin extent
(found as OLD, checked by hash) with NEW of the same size, then check NEW's hash in place and BASE == OUT outside it
(T111/T117 protocol: kernel, embedder, judge and manual vectors stay byte-identical)."""
import hashlib, mmap, os, shutil, sys
base, out, old, new = sys.argv[1:]
n = os.path.getsize(old)
assert os.path.getsize(new) == n, "the new model must have the old file's size"
def fh(p, a=0, b=None):
    d, f = hashlib.sha256(), open(p, "rb")
    f.seek(a); left = (b if b is not None else os.path.getsize(p)) - a
    while left > 0:
        c = f.read(min(1 << 26, left)); d.update(c); left -= len(c)
    return d.hexdigest()
ho, hn = fh(old), fh(new)
shutil.copyfile(base, out + ".tmp")
with open(out + ".tmp", "r+b") as f:
    m = mmap.mmap(f.fileno(), 0)
    head = open(old, "rb").read(1 << 20)
    i = m.find(head)
    assert i >= 0 and m.find(head, i + 1) < 0, "old model not found once in the ISO"
    assert hashlib.sha256(m[i:i + n]).hexdigest() == ho, "ISO extent differs from OLD"
    fn = open(new, "rb")
    for o in range(0, n, 1 << 26):
        m[i + o:i + min(n, o + (1 << 26))] = fn.read(min(n, o + (1 << 26)) - o)
    m.flush()
    assert hashlib.sha256(m[i:i + n]).hexdigest() == hn
os.rename(out + ".tmp", out)
assert fh(base, 0, i) == fh(out, 0, i) and fh(base, i + n) == fh(out, i + n), "bytes outside the extent differ"
print(f"{out}: model extent at byte {i}, {n} bytes: {ho[:16]} -> {hn[:16]}; outside identical")
