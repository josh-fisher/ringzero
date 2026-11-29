#!/usr/bin/env python3
"""cmp.py A B: per-item first-call changes between two runs (tags under build/t92, chunks A-0.. merged)."""
import json, sys, glob, os
sys.path.insert(0, 'tools')
from tooleval300 import judge
def load(tag):
    rs = []
    for f in sorted(glob.glob(f'build/t92/{tag}-*/eval.json')):
        rs += json.load(open(f))['results']['t300']
    return {r['item']['text']: (r, judge(r['item'], r['out'])) for r in rs}
a, b = load(sys.argv[1]), load(sys.argv[2])
cls = {}
for t in b:
    if t not in a: continue
    ra, rb = a[t][1], b[t][1]; c = b[t][0]['item']['cls']
    x = cls.setdefault(c, [0, 0, 0]); x[0] += 1; x[1] += ra['first_right']; x[2] += rb['first_right']
    if ra['first_right'] != rb['first_right'] or ra['outcome'] != rb['outcome']:
        print(f"{'+' if rb['first_right'] > ra['first_right'] else '-' if rb['first_right'] < ra['first_right'] else '='} {c:15} {t!r}: {ra['outcome']} {ra['calls'][:2]} -> {rb['outcome']} {rb['calls'][:2]} {json.dumps(rb['first_args'], ensure_ascii=False)[:90]}")
print('class n A B'); [print(c, *v) for c, v in sorted(cls.items())]
print('total', sum(v[0] for v in cls.values()), sum(v[1] for v in cls.values()), sum(v[2] for v in cls.values()))
