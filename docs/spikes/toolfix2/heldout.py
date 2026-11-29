#!/usr/bin/env python3
"""heldout.py MODEL TAG: T82 baseline, T92 final and T93 (build/t93/TAG-*) side by side: first call right per split
with Wilson CIs, exact args, malformed, y/N, the old misses, new misses, and the per-class held-out table."""
import json, sys, glob
sys.path.insert(0, 'tools')
from tooleval300 import judge, pct


def load(pat):
    rs = []
    for f in sorted(glob.glob(pat)):
        rs += json.load(open(f))['results']['t300']
    return {r['item']['text']: (r['item'], judge(r['item'], r['out'])) for r in rs}


m, tag = sys.argv[1], sys.argv[2]
runs = {'T82': load(f'docs/spikes/tooleval300/{m}-*.json'), 'T92': load(f'docs/spikes/toolfix1/f{m[0]}-*.json'),
        'T93': load(f'build/t93/{tag}-*/eval.json')}
b = runs['T93']
for sp in ('held-out', 'tune', None):
    ts = [t for t in b if sp is None or b[t][0]['split'] == sp]
    print(f"{sp or 'all'} (n={len(ts)}):")
    for k, a in runs.items():
        j = [a[t][1] for t in ts]
        print(f"  {k}: first call right {pct(sum(x['first_right'] for x in j), len(ts))}; "
              f"fully right {sum(x['outcome'] == 'ok' for x in j)}; "
              f"exact args {sum(x['args_exact'] is True for x in j)}/{sum(x['args_exact'] is not None for x in j)}; "
              f"malformed {sum(x['outcome'] == 'malformed' for x in j)}; declined {sum(x['declined'] > 0 for x in j)}; "
              f"yn_wrong {sum(x['yn_wrong'] for x in j)}")
for t in b:
    if b[t][1]['yn_wrong']:
        print(f"  T93 yn_wrong: {b[t][0]['split']} {b[t][0]['cls']} {t!r} {b[t][1]['calls'][:3]}")
for ref in ('T82', 'T92'):
    a = runs[ref]
    ts = [t for t in b if b[t][0]['split'] == 'held-out']
    print(f"\nheld-out changes against {ref}:")
    for t in ts:
        x, y = a[t][1]['first_right'], b[t][1]['first_right']
        if x != y:
            print(f"  {'+' if y else '-'} {b[t][0]['cls']:15} {t!r}: {a[t][1]['calls'][:2]} -> {b[t][1]['calls'][:2]} "
                  f"{json.dumps(b[t][1]['first_args'], ensure_ascii=False)[:70]}")
print("\n| class | n | T82 | T92 | T93 |\n|---|---:|---|---|---|")
cl = {}
for t in b:
    if b[t][0]['split'] == 'held-out':
        cl.setdefault(b[t][0]['cls'], []).append(t)
for c, ts in sorted(cl.items()):
    print(f"| {c} | {len(ts)} | " + " | ".join(pct(sum(runs[k][t][1]['first_right'] for t in ts), len(ts)) for k in runs) + " |")
