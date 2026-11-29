#!/usr/bin/env python3
"""diff.py A.json B.json: per-prompt changes (first call, outcome, exact args) between two merged tune runs."""
import json, sys
sys.path.insert(0, 'tools')
from tooleval300 import judge
def load(p):
    return {r['item']['text']: (r['item'], judge(r['item'], r['out'])) for r in json.load(open(p))['results']}
a, b = load(sys.argv[1]), load(sys.argv[2])
for k, r in (('A', a), ('B', b)):
    j = [x[1] for x in r.values()]
    print(f"{k}: n {len(j)}, first call right {sum(x['first_right'] for x in j)}, exact args "
          f"{sum(x['args_exact'] is True for x in j)}/{sum(x['args_exact'] is not None for x in j)}, malformed "
          f"{sum(x['outcome'] == 'malformed' for x in j)}, yn_wrong {sum(x['yn_wrong'] for x in j)}, "
          f"declined {sum(x['declined'] > 0 for x in j)}")
for t, (it, y) in b.items():
    x = a[t][1]
    if (x['first_right'], x['outcome'], x['args_exact']) != (y['first_right'], y['outcome'], y['args_exact']):
        s = '+' if y['first_right'] > x['first_right'] else '-' if y['first_right'] < x['first_right'] else '='
        print(f"{s} {it['cls']:15} {t!r}: {x['outcome']} {x['calls'][:2]} args_exact={x['args_exact']} -> "
              f"{y['outcome']} {y['calls'][:2]} args_exact={y['args_exact']} "
              f"{json.dumps(y['first_args'], ensure_ascii=False)[:90]}")
