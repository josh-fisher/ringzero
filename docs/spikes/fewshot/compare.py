#!/usr/bin/env python3
"""T115: few-shot examples off vs on, EVAL v2 fast in-OS, one model per call.

  compare.py MODEL OFF_DIR,OFF_DIR2 ON_DIR,ON_DIR2     (run folders holding eval.json)

Scored with ds2eval.judge on the current labels (by eid). Prints first call right and turn outcome right (T116) for
both arms, the paired delta with a 95% bootstrap interval over items, fixed / broken counts, per-class rows (both
metrics) and the items that changed."""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RZ = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(RZ, "tools", "toolds2"))
sys.path.insert(0, os.path.join(RZ, "tools"))
import ds2eval as E  # noqa: E402


def load(dirs):
    d = os.path.join(RZ, "docs", "spikes", "toolds2")
    cur = {i["eid"]: i for i in E.items([os.path.join(d, "eval_test.jsonl"), os.path.join(d, "eval_dev.jsonl")])}
    rows = {}
    for p in dirs.split(","):
        for r in json.load(open(os.path.join(p, "eval.json")))["results"]["ds2"]:
            if r["item"]["eid"] in cur:
                it = cur[r["item"]["eid"]]
                rows[it["eid"]] = dict(item=it, **E.judge(it, r["out"]))
    return rows


def boot_ci(pairs, n=10000, seed=1):
    rng = random.Random(seed)
    ds = sorted(sum(b - a for a, b in (pairs[rng.randrange(len(pairs))] for _ in pairs)) / len(pairs) for _ in range(n))
    return ds[int(0.025 * n)], ds[int(0.975 * n)]


def main():
    model, off_d, on_d = sys.argv[1:4]
    off, on = load(off_d), load(on_d)
    ids = sorted(set(off) & set(on))
    n = len(ids)
    print(f"{model}: {n} items in both runs (off {len(off)}, on {len(on)})")
    for key, name in (("first_right", "first call right"), ("turn_right", "turn outcome right")):
        pairs = [(int(bool(off[i][key])), int(bool(on[i][key]))) for i in ids]
        a, b = sum(x for x, _ in pairs), sum(y for _, y in pairs)
        lo, hi = boot_ci(pairs)
        print(f"  {name}: off {a}/{n} = {100 * a / n:.1f}%, on {b}/{n} = {100 * b / n:.1f}%, delta {100 * (b - a) / n:+.1f} "
              f"[95% CI {100 * lo:+.1f}, {100 * hi:+.1f}], fixed {sum(y > x for x, y in pairs)}, broken {sum(x > y for x, y in pairs)}")
    nc = [i for i in ids if not off[i]["item"]["expect"]]
    print(f"  no-call items (expect empty): first call right off {sum(bool(off[i]['first_right']) for i in nc)}/{len(nc)}, "
          f"on {sum(bool(on[i]['first_right']) for i in nc)}/{len(nc)}; outcome off {sum(bool(off[i]['turn_right']) for i in nc)}, "
          f"on {sum(bool(on[i]['turn_right']) for i in nc)}")
    print("\n| class | n | first off | first on | outcome off | outcome on |\n|---|---:|---:|---:|---:|---:|")
    for c in sorted({off[i]["item"]["cls"] for i in ids}):
        s = [i for i in ids if off[i]["item"]["cls"] == c]
        f = lambda R, k: sum(bool(R[i][k]) for i in s)
        print(f"| {c} | {len(s)} | {f(off, 'first_right')} | {f(on, 'first_right')} | {f(off, 'turn_right')} | {f(on, 'turn_right')} |")
    print("\nchanged items (outcome off -> on):")
    for i in ids:
        if bool(off[i]["turn_right"]) != bool(on[i]["turn_right"]) or bool(off[i]["first_right"]) != bool(on[i]["first_right"]):
            print(f"  {i} {off[i]['item']['cls']:14} first {int(bool(off[i]['first_right']))}->{int(bool(on[i]['first_right']))} "
                  f"outcome {int(bool(off[i]['turn_right']))}->{int(bool(on[i]['turn_right']))} "
                  f"{off[i]['calls'][:3]} -> {on[i]['calls'][:3]}: {off[i]['item']['text'][:60]!r}")


if __name__ == "__main__":
    main()
