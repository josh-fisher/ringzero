import json, sys, re
from collections import Counter
d = json.load(open(sys.argv[1]))["results"]["ds2"]
q = Counter(); tot = Counter(); yn = 0; ex = []
for r in d:
    it = r["item"]; cat = it["cls"]
    tot[cat] += 1
    o = r["out"]
    n = len(re.findall(r"\[agent\] the agent .*(in this turn and now wants|without reading it first)", o))
    yn += o.count("[y/N]")
    if n:
        q[cat] += 1; ex.append((cat, r["text"] if isinstance(r["text"], str) else r["text"][-1], [l for l in o.splitlines() if "[agent] the agent" in l][:1]))
print("items", len(d), "items with a turn-gate question", sum(q.values()), "all y/N", yn)
print("by class:", dict(q), "of", dict(tot))
for e in ex: print(e)
