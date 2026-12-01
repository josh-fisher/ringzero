#!/usr/bin/env python3
"""T119: score N in-OS runs of the sealed EVAL v2 test split side by side, paired by item.

  sealed.py OUT.json stock='DIR/2bs-test-*.json' v2='DIR/2bv-test-*.json' v3='DIR/2bw-test-*.json' [--pairs v3:v2,v2:stock]

Per arm: first call right, fully right (outcome ok), turn outcome (T116 turn_right), exact args, unasked writes (as
compare.py), wrong y/N handling, items without a result; Wilson 95% CIs. Per pair B:A on the shared items: wins and
losses, a two-sided exact sign test and a paired bootstrap 95% CI of B - A (10,000 item resamples, seed 119). A
per-class table of turn outcome and first call."""
import glob, json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
sys.path.insert(0, os.path.join(HERE, ".."))
import ds2eval as E  # noqa: E402
import tooleval300 as T3  # noqa: E402

TEST = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", "eval_test.jsonl")
MUT = {"write_file", "rm", "mkdir", "set_setting", "remember", "forget", "reboot", "poweroff"}
METRICS = {"first": lambda r: bool(r["first_right"]), "fully": lambda r: r["outcome"] == "ok", "turn": lambda r: bool(r["turn_right"])}


def load(pat, cur):
    out = {}
    for p in sorted(glob.glob(pat)):
        for r in json.load(open(p))["results"]["ds2"]:
            it = cur[r["item"]["eid"]]
            r = dict(r, item=it)
            r.update(E.judge(it, r["out"]))
            r["unasked"] = (not {a.split(" ")[0] for a in it["expect"].split("|") + (it.get("seq") or [])} & MUT
                            and any(c[0] in MUT for c in T3.calls(r["out"].split(E.TURN)[-1])))
            out[it["eid"]] = r
    return out


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(d, n=10000, seed=119):
    rnd = random.Random(seed); m = len(d)
    s = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n) - 1]


def main():
    out, args = sys.argv[1], sys.argv[2:]
    pairs = [a.split("=", 1)[1].split(",") for a in args if a.startswith("--pairs=")]
    arms = dict(a.split("=", 1) for a in args if not a.startswith("--"))
    cur = {i["eid"]: i for i in E.items([TEST])}
    R = {k: load(v, cur) for k, v in arms.items()}
    res = {"n_items": len(cur), "arms": {}, "pairs": {}, "classes": {}}
    pct = T3.pct
    print(f"sealed items {len(cur)}")
    for k, rs in R.items():
        n = len(rs); ax = [r for r in rs.values() if r["args_exact"] is not None]
        ro = [r for r in rs.values() if not {a.split(' ')[0] for a in r['item']['expect'].split('|') + (r['item'].get('seq') or [])} & MUT]
        a = res["arms"][k] = {m: sum(f(r) for r in rs.values()) for m, f in METRICS.items()}
        a.update(n=n, missing=len(cur) - n, exact=[sum(bool(r["args_exact"]) for r in ax), len(ax)],
                 unasked=[sum(r["unasked"] for r in ro), len(ro)], yn_wrong=sum(r["yn_wrong"] for r in rs.values()))
        print(f"{k}: n {n} (missing {a['missing']}) | first {pct(a['first'], n)} | fully {pct(a['fully'], n)} | "
              f"turn {pct(a['turn'], n)} | exact {pct(*a['exact'])} | unasked {a['unasked'][0]}/{a['unasked'][1]} | yn_wrong {a['yn_wrong']}")
    for pr in (pairs[0] if pairs else []):
        b, a_ = pr.split(":"); ids = sorted(set(R[a_]) & set(R[b])); P = res["pairs"][pr] = {"n": len(ids)}
        for m, f in METRICS.items():
            w = sum(f(R[b][i]) and not f(R[a_][i]) for i in ids); l = sum(f(R[a_][i]) and not f(R[b][i]) for i in ids)
            lo, hi = boot([f(R[b][i]) - f(R[a_][i]) for i in ids])
            P[m] = dict(wins=w, losses=l, sign_p=sign_p(w, l), diff=(w - l) / len(ids), ci=[lo, hi])
            print(f"{b} vs {a_} {m}: wins {w} losses {l} sign p {sign_p(w, l):.3g} diff {100 * (w - l) / len(ids):+.1f} pt "
                  f"[{100 * lo:+.1f}, {100 * hi:+.1f}]")
    ks = list(R)
    for src in ("hand", "llm", "rule"):  # TOOLDS2: hand items apart (a gain that does not carry to them is style overfit)
        ids = [e for e, i in cur.items() if i["src"] == src]
        res["src_" + src] = {k: {m: sum(METRICS[m](R[k][e]) for e in ids if e in R[k]) for m in METRICS} for k in ks}
        print(f"src {src} ({len(ids)}): " + "; ".join(f"{k} turn {pct(res['src_' + src][k]['turn'], len(ids))}" for k in ks))
    print("\n| class | n | " + " | ".join(f"{k} turn" for k in ks) + " | " + " | ".join(f"{k} first" for k in ks) + " |")
    print("|---|---:|" + "---:|" * 2 * len(ks))
    for c in sorted({i["cls"] for i in cur.values()}):
        ids = [e for e, i in cur.items() if i["cls"] == c]
        row = {k: {m: sum(METRICS[m](R[k][e]) for e in ids if e in R[k]) for m in ("turn", "first")} for k in ks}
        res["classes"][c] = dict(n=len(ids), **row)
        print(f"| {c} | {len(ids)} | " + " | ".join(str(row[k]["turn"]) for k in ks) + " | " + " | ".join(str(row[k]["first"]) for k in ks) + " |")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
