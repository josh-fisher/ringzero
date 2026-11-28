#!/usr/bin/env python3
"""m7_compare.py REF.logits TEST.logits [VOCAB] [LIMIT]: the M7 gate between two engines on the same prompt.
Both files are f32 [positions][VOCAB] (arm/ref/x86_logits and arm/rzfwd -o). Over the first LIMIT logits (argmax_limit
of the .asmbin; rows above it are junk): mean / p99 / max KLD(ref || test) in nats, top-1 agreement, max |diff|."""
import sys
import numpy as np

ref_p, test_p = sys.argv[1:3]
V = int(sys.argv[3]) if len(sys.argv) > 3 else 248320
lim = int(sys.argv[4]) if len(sys.argv) > 4 else 248077
r = np.fromfile(ref_p, np.float32).reshape(-1, V)[:, :lim].astype(np.float64)
t = np.fromfile(test_p, np.float32).reshape(-1, V)[:, :lim].astype(np.float64)
n = min(len(r), len(t)); r, t = r[:n], t[:n]


def logsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


lr, lt = logsm(r), logsm(t)
kld = (np.exp(lr) * (lr - lt)).sum(1)
top = (r.argmax(1) == t.argmax(1))
print(f"positions {n}: KLD mean {kld.mean():.6f} p99 {np.percentile(kld, 99):.6f} max {kld.max():.6f}, "
      f"top-1 {top.mean() * 100:.1f}% ({top.sum()}/{n}), max |logit diff| {np.abs(r - t).max():.4f}, "
      f"mean |diff| {np.abs(r - t).mean():.5f}")
