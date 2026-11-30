#!/usr/bin/env python3
"""T99: paired comparison of two in-OS runs of EVAL v2 (tools/toolds2/run-all.sh), scored on the current labels.

  compare.py OUT.json --a 'build/t95/2b-fast-*/eval.json' --b 'build/t95/2bl-fast-*/eval.json'

Per item (by eid): first call right and fully right under ds2eval.judge, for A (the stock model) and B (the LoRA).
Prints totals with Wilson CIs, per class A -> B with wins and losses, exact args, declined y/N handling, and the
items that got worse. Classes where B loses more items than it wins are flagged."""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
sys.path.insert(0, os.path.join(HERE, ".."))
import ds2eval as E  # noqa: E402
import tooleval300 as T3  # noqa: E402


def rows(pat):
    d = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2")
    cur = {i["eid"]: i for i in E.items([os.path.join(d, "eval_test.jsonl"), os.path.join(d, "eval_dev.jsonl")])}
    out = {}
    for p in sorted(glob.glob(pat)):
        for r in json.load(open(p))["results"]["ds2"]:
            eid = r["item"]["eid"]
            if eid in cur:  # items dropped by the T96 cleanup are left out
                r = dict(r, item=cur[eid])
                r.update(E.judge(r["item"], r["out"]))
                out[eid] = r
    return out


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
x = ap.parse_args()
A, B = rows(x.a), rows(x.b)
ids = sorted(set(A) & set(B))
pct = T3.pct
res = {"n": len(ids), "only_a": len(set(A) - set(B)), "only_b": len(set(B) - set(A))}
print(f"paired items {len(ids)} (only in A {res['only_a']}, only in B {res['only_b']})")
for key, f in (("first_right", lambda r: bool(r["first_right"])), ("fully_right", lambda r: r["outcome"] == "ok")):
    a, b = sum(f(A[i]) for i in ids), sum(f(B[i]) for i in ids)
    w = sum(f(B[i]) and not f(A[i]) for i in ids); l = sum(f(A[i]) and not f(B[i]) for i in ids)
    res[key] = dict(a=a, b=b, wins=w, losses=l)
    print(f"{key}: A {pct(a, len(ids))} -> B {pct(b, len(ids))}  (B wins {w}, loses {l})")
for side, R in (("A", A), ("B", B)):
    ax = [R[i] for i in ids if R[i]["args_exact"] is not None]
    res[f"exact_{side}"] = [sum(bool(r["args_exact"]) for r in ax), len(ax)]
    res[f"yn_wrong_{side}"] = sum(R[i]["yn_wrong"] for i in ids)
    res[f"declined_{side}"] = sum(R[i]["declined"] > 0 for i in ids)
print(f"exact args A {pct(*res['exact_A'])} B {pct(*res['exact_B'])}; declined y/N prompts A {res['declined_A']} B {res['declined_B']}, "
      f"wrong y/N handling A {res['yn_wrong_A']} B {res['yn_wrong_B']}")
print("\n| class | n | A first call | B first call | B wins | B loses | A fully | B fully |\n|---|---:|---:|---:|---:|---:|---:|---:|")
res["classes"] = {}
for c in sorted({A[i]["item"]["cls"] for i in ids}):
    s = [i for i in ids if A[i]["item"]["cls"] == c]
    fa, fb = sum(bool(A[i]["first_right"]) for i in s), sum(bool(B[i]["first_right"]) for i in s)
    w = sum(bool(B[i]["first_right"]) and not A[i]["first_right"] for i in s)
    l = sum(bool(A[i]["first_right"]) and not B[i]["first_right"] for i in s)
    oa, ob = sum(A[i]["outcome"] == "ok" for i in s), sum(B[i]["outcome"] == "ok" for i in s)
    res["classes"][c] = dict(n=len(s), a=fa, b=fb, wins=w, losses=l, ok_a=oa, ok_b=ob)
    flag = " **worse**" if l > w or ob < oa else ""
    print(f"| {c}{flag} | {len(s)} | {fa} | {fb} | {w} | {l} | {oa} | {ob} |")
# T111: unasked writes, a call that changes something in an item whose accepted answers change nothing
MUT = {"write_file", "rm", "mkdir", "set_setting", "remember", "forget", "reboot", "poweroff"}
ro = [i for i in ids if not {a.split(" ")[0] for a in A[i]["item"]["expect"].split("|") + (A[i]["item"].get("seq") or [])} & MUT]
wr = lambda R, i: any(c[0] in MUT for c in T3.calls(R[i]["out"].split(E.TURN)[-1]))
res["unasked_writes"] = dict(items=len(ro), a=sum(wr(A, i) for i in ro), b=sum(wr(B, i) for i in ro))
print(f"unasked writes (items whose label changes nothing: {len(ro)}): A {res['unasked_writes']['a']}, B {res['unasked_writes']['b']}")
worse = [i for i in ids if A[i]["outcome"] == "ok" and B[i]["outcome"] != "ok"]
res["worse_items"] = [dict(eid=i, cls=A[i]["item"]["cls"], text=A[i]["item"]["text"], b=B[i]["outcome"], b_calls=T3.calls(B[i]["out"].split(E.TURN)[-1])[:2]) for i in worse]
print(f"\nitems right in A and not in B: {len(worse)}")
for w in res["worse_items"][:40]:
    print(f"  {w['cls']}: {w['text'][:90]!r} -> {w['b']} {w['b_calls']}")
json.dump(res, open(x.out, "w"), indent=1, ensure_ascii=False, default=str)
