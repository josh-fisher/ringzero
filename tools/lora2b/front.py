#!/usr/bin/env python3
"""T99: the Pareto table, general drift vs tool-call gain, from pareto.sh outputs.

  front.py DIR STOCK.hf.jsonl      DIR holds NAME.kld.json (q4_kld.py, plan none) and NAME.hf.jsonl (hfeval.py run)

Per checkpoint: KLD mean and top-1 against the base (gate: <= 0.04 and >= 92%), PPL change, prose KLD, and the proxy
first call right on dev fast and dev hand, with the share of the full-run hand gain kept."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
sys.path.insert(0, os.path.join(HERE, ".."))
import hfeval as H  # noqa: E402
import ds2eval as E  # noqa: E402
import tooleval300 as T3  # noqa: E402
import validate as V  # noqa: E402

cur = {i["eid"]: i for i in E.items([os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", "eval_dev.jsonl")])}


def proxy(p):
    n, k = {}, {}
    for l in open(p):
        r = json.loads(l)
        it = cur[r["eid"]]
        name, args = H.first_call(r["gen"])
        alts = [a for a in it["expect"].split("|") if a]
        ok = (not alts or "-" in alts) if name is None else bool(alts) and T3.accepts(it["expect"], name, args) and V.rules_ok(it["args"], args)
        n[r["set"]] = n.get(r["set"], 0) + 1
        k[r["set"]] = k.get(r["set"], 0) + ok
    return {s: (k[s], n[s]) for s in n}


d, stock = sys.argv[1], sys.argv[2]
st = proxy(stock)
rows = []
for kp in sorted(glob.glob(os.path.join(d, "*.kld.json"))):
    name = os.path.basename(kp)[:-9]
    a = json.load(open(kp))["results"]["none"]
    hp = os.path.join(d, name + ".hf.jsonl")
    px = proxy(hp) if os.path.exists(hp) else {}
    rows.append((name, a, px))
print(f"stock: fast {T3.pct(*st['fast'])}, hand {T3.pct(*st['hand'])}\n")
print("| checkpoint | KLD | top-1 | PPL | prose KLD | gate | proxy fast | proxy hand |\n|---|---:|---:|---:|---:|---|---:|---:|")
for name, a, px in rows:
    g = "pass" if a["all"]["kld_mean"] <= 0.04 and a["all"]["top1"] >= 0.92 else "fail"
    f = lambda s: f"{px[s][0]}/{px[s][1]} = {100 * px[s][0] / px[s][1]:.1f}%" if s in px else "-"
    print(f"| {name} | {a['all']['kld_mean']:.4f} | {100 * a['all']['top1']:.1f}% | {a['all']['ppl_q']:.2f} "
          f"({100 * (a['all']['ppl_q'] / a['all']['ppl_ref'] - 1):+.1f}%) | {a['prose']['kld_mean']:.4f} | {g} | {f('fast')} | {f('hand')} |")
