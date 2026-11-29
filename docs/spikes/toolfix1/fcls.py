#!/usr/bin/env python3
"""fcls.py MODEL TAG: T82 baseline (docs/spikes/tooleval300/MODEL-*.json) against build/t92/TAG-*: first call right per
split with Wilson CIs, per scorer class, and the four T92 failure classes (from the baseline's failing calls)."""
import json, sys, glob
sys.path.insert(0, 'tools')
from tooleval300 import judge, pct
def load(pat):
    rs = []
    for f in sorted(glob.glob(pat)):
        rs += json.load(open(f))['results']['t300']
    return {r['item']['text']: (r['item'], judge(r['item'], r['out'])) for r in rs}
m, tag = sys.argv[1], sys.argv[2]
a, b = load(f'docs/spikes/tooleval300/{m}-*.json'), load(f'build/t92/{tag}-*/eval.json')
def fc(it, j):  # T92 failure class of a baseline miss
    if j['first_right']: return None
    c = j['calls'][0] if j['calls'] else ''
    if it['cls'] == 'settings_shell': return '2 !set key mapped onto a tool'
    if it['cls'] == 'ask_user': return '3 ambiguous request acted on'
    if c == 'recall' or (it['cls'] == 'memory' and c == 'meminfo'): return '4 recall for the wrong kind of memory'
    if c in ('run_code', 'run_wasm'): return '1 a program instead of the file or tool'
    if not c: return '5 missing call'
    return 'other'
for sp in ('held-out', 'tune', None):
    ts = [t for t in b if sp is None or b[t][0]['split'] == sp]
    print(f"{sp or 'all'}: baseline {pct(sum(a[t][1]['first_right'] for t in ts), len(ts))} -> {pct(sum(b[t][1]['first_right'] for t in ts), len(ts))}; "
          f"exact args {sum(b[t][1]['args_exact'] is True for t in ts)}/{sum(b[t][1]['args_exact'] is not None for t in ts)} "
          f"(baseline {sum(a[t][1]['args_exact'] is True for t in ts)}/{sum(a[t][1]['args_exact'] is not None for t in ts)}); "
          f"malformed {sum(b[t][1]['outcome'] == 'malformed' for t in ts)}; yn_wrong {sum(b[t][1]['yn_wrong'] for t in ts)} "
          f"(baseline {sum(a[t][1]['yn_wrong'] for t in ts)}); declined {sum(b[t][1]['declined'] > 0 for t in ts)}")
for sp in ('held-out', None):
    ts = [t for t in b if sp is None or b[t][0]['split'] == sp]
    print(f"\nfailure classes ({sp or 'all'}): baseline misses now right / still wrong")
    fs = {}
    for t in ts:
        k = fc(*a[t])
        if k: fs.setdefault(k, [0, 0])[0 if b[t][1]['first_right'] else 1] += 1
    for k, v in sorted(fs.items()): print(f"  {k}: {v[0]} fixed, {v[1]} still wrong (of {sum(v)})")
    br = [t for t in ts if a[t][1]['first_right'] and not b[t][1]['first_right']]
    print(f"  new misses (right in the baseline): {len(br)}")
    for t in br: print(f"    {b[t][0]['cls']:15} {t!r}: {b[t][1]['outcome']} {b[t][1]['calls'][:2]} {json.dumps(b[t][1]['first_args'], ensure_ascii=False)[:80]}")
print("\n| class | n | baseline | T92 |\n|---|---:|---|---|")
cl = {}
for t in b:
    if b[t][0]['split'] == 'held-out': cl.setdefault(b[t][0]['cls'], []).append(t)
for c, ts in sorted(cl.items()):
    print(f"| {c} | {len(ts)} | {pct(sum(a[t][1]['first_right'] for t in ts), len(ts))} | {pct(sum(b[t][1]['first_right'] for t in ts), len(ts))} |")
