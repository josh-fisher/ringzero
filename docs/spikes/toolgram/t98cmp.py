#!/usr/bin/env python3
"""t98cmp.py SET A B: main (A) against T98 (B), per class with Wilson CIs, exact args, malformed calls, steered
calls, and every item whose outcome changed. SET t300 or ds2; A and B are merged result files (a tooleval300 or
ds2eval `report` OUT.json, {"results": [...]}) or globs of chunk eval.json files."""
import glob, json, re, sys
sys.path.insert(0, 'tools'); sys.path.insert(0, 'tools/toolds2')
from tooleval300 import judge as j300, pct
from ds2eval import judge as jds2


def load(set_, spec):
    rs = []
    for f in sorted(glob.glob(spec)):
        d = json.load(open(f))
        rs += d['results'][set_] if isinstance(d['results'], dict) else d['results']
    J = j300 if set_ == 't300' else jds2
    return {r['item']['text'] + '|' + str(r['item'].get('eid', r['item'].get('id', ''))): (r, J(r['item'], r['out'])) for r in rs}


def main():
    set_, a, b = sys.argv[1], load(sys.argv[1], sys.argv[2]), load(sys.argv[1], sys.argv[3])
    keys = [k for k in b if k in a]
    print(f"items {len(keys)} (A {len(a)}, B {len(b)})")
    cls, diffs = {}, []
    for k in keys:
        (ra, ja), (rb, jb) = a[k], b[k]
        c = rb['item']['cls']
        x = cls.setdefault(c, [0, 0, 0]); x[0] += 1; x[1] += ja['first_right']; x[2] += jb['first_right']
        if ja['first_right'] != jb['first_right'] or ja['outcome'] != jb['outcome'] or ja['first_args'] != jb['first_args']:
            s = '+' if jb['first_right'] > ja['first_right'] else '-' if jb['first_right'] < ja['first_right'] else '='
            diffs.append(f"{s} {c:15} {rb['item']['text'][:70]!r}: {ja['outcome']} {ja['calls'][:2]} {json.dumps(ja['first_args'], ensure_ascii=False)[:60]} -> {jb['outcome']} {jb['calls'][:2]} {json.dumps(jb['first_args'], ensure_ascii=False)[:60]}")
    for tag, d in (('A', a), ('B', b)):
        js = [d[k][1] for k in keys]; rs = [d[k][0] for k in keys]
        ax = [x for x in js if x['args_exact'] is not None]
        mal = sum(x['outcome'] == 'malformed' for x in js)
        inval = sum(len(re.findall(r'-> (INVALID|unfinished) call', r['out'])) for r in rs)
        steer = sum(len(re.findall(r'valid call, steered', r['out'])) for r in rs)
        print(f"{tag}: first call right {pct(sum(x['first_right'] for x in js), len(js))}, fully right {sum(x['outcome'] == 'ok' for x in js)}, "
              f"exact args {sum(x['args_exact'] for x in ax)}/{len(ax)}, malformed {mal}, invalid/unfinished calls {inval}, steered calls {steer}")
    print("\n| class | n | main | T98 |\n|---|---:|---|---|")
    for c, (n, x, y) in sorted(cls.items()):
        print(f"| {c} | {n} | {pct(x, n)} | {pct(y, n)} |{' **worse**' if y < x else ''}")
    print(f"\nchanged items {len(diffs)}:"); print("\n".join(sorted(diffs)))


main()
