#!/usr/bin/env python3
"""T103: the tuned decider-0.8b against the zero-shot judges of T102, on the T97 test half (odd eids).

  eval_ft.py STATES2.jsonl SCORES2.json FT_SCORES.json VAL.jsonl [--epoch N] > res_ft.txt

Thresholds: the tuned model (and the same-code stock pass, epoch 0) use the largest threshold with at most 5% false
"no" on the right turns of the validation split (real traces, families never trained on); the T102 zero-shot judges
keep their T102 threshold, fitted on the even eids. Metrics as T101/T102 (analyze.py): recall = failed turns judged
"no", fno = right turns judged "no", oracle = the 5% threshold fitted on the test slice itself, fixable = failed turns
the retry loop could fix.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goaljudge"))
import analyze as A  # noqa: E402

GOOD = ("done", "only asked or answered")


def main():
    a = sys.argv[1:]
    rows = [json.loads(l) for l in open(a[0])]
    for r in rows:
        r["id"] = f"{r['model']}:{r['eid']}"
        r["dev"] = int(r["eid"].split("-")[1]) % 2 == 0
    sc2, ft, val = json.load(open(a[1])), json.load(open(a[2])), [json.loads(l) for l in open(a[3])]
    ep = str(int(a[a.index("--epoch") + 1])) if "--epoch" in a else str(ft["picked_epoch"])
    names = ft["names"]
    vy = [r["label"] in GOOD for r in val]
    judges = {}  # name -> (scores by id, threshold, how)
    for tag, e in (("decider-0.8b stock (this code)", "0"), (f"decider-0.8b tuned (epoch {ep})", ep)):
        vp = [sum(p for p, n in zip(pr, names) if n in GOOD) for pr in ft["epochs"][e]["val"]]
        t = A.thr_at(vp, vy)
        judges[tag] = ({i: s["c2"] for i, s in ft["epochs"][e]["test"].items()}, t, "val")
        va = A.auroc([1 - x for x, y in zip(vp, vy) if not y], [1 - x for x, y in zip(vp, vy) if y])
        print(f"{tag}: val AUROC {va:.3f}, val threshold {t:.3f} (val {len(val)} rows, {sum(not y for y in vy)} failed)")
    for name, q in (("decider-0.8b", "c2"), ("decider-2b", "c1"), ("qwen-4b", "a3")):
        d = {i: s[q] for i, s in sc2[name].items()}
        dv = [r for r in rows if r["dev"]]
        judges[f"{name} zero-shot {q} (T102)"] = (d, A.thr_at([d[r["id"]] for r in dv], [r["ok"] for r in dv]), "dev")
    judges["rule R1|R2"] = ({r["id"]: 0.0 if A.rule_r1(r) or A.rule_r2(r) else 1.0 for r in rows}, 0.5, "-")
    stock = [ft["epochs"]["0"]["test"][r["id"]]["c2"] for r in rows]
    t102 = [sc2["decider-0.8b"][r["id"]]["c2"] for r in rows]
    print(f"check: this code's stock c2 vs T102 decider-0.8b c2, max abs diff {max(abs(x - y) for x, y in zip(stock, t102)):.4f}\n")

    def block(sel, d, t):
        s = [r for r in rows if sel(r)]
        p = [d[r["id"]] for r in s]; y = [r["ok"] for r in s]
        tp, nf, fn, nr = A.at(p, y, t)
        to = A.thr_at(p, y)
        tpo, _, fno_o, _ = A.at(p, y, to)
        fx = [d[r["id"]] < t for r in s if A.fixable(r)]
        return dict(n=len(s), nf=nf, nr=nr, auroc=A.auroc([1 - x for x, o in zip(p, y) if not o], [1 - x for x, o in zip(p, y) if o]),
                    ece=A.ece(p, y), rec=tp, fno=fn, rec_o=tpo, fno_o=fno_o, fix=sum(fx), nfix=len(fx))

    pc = lambda k, n: f"{k}/{n} = {100 * k / max(1, n):.0f}%"
    print("TEST half (odd eids), all turns: AUROC, ECE, recall / false no at the fitted threshold, oracle 5%, fixable caught")
    print("| judge | turns | n (failed) | AUROC | ECE | recall / fno at t | oracle 5%: recall / fno | fixable caught |")
    print("|---|---|---|---|---|---|---|---|")
    for j, (d, t, how) in judges.items():
        for m in ("4b", "2b"):
            b = block(lambda r: not r["dev"] and r["model"] == m, d, t)
            orc = f"{pc(b['rec_o'], b['nf'])} / {pc(b['fno_o'], b['nr'])}" if not j.startswith("rule") else "(binary)"
            print(f"| {j} | {m.upper()} | {b['n']} ({b['nf']}) | {b['auroc']:.3f} | {b['ece']:.3f} | "
                  f"{pc(b['rec'], b['nf'])} / {pc(b['fno'], b['nr'])} | {orc} | {b['fix']}/{b['nfix']} |")
    print("\nIT / EN on the test half: AUROC (failed turns), recall / false no at t")
    print("| judge | 4B EN | 4B IT | 2B EN | 2B IT |")
    print("|---|---|---|---|---|")
    for j, (d, t, how) in judges.items():
        cells = []
        for m in ("4b", "2b"):
            for lg in ("en", "it"):
                b = block(lambda r: not r["dev"] and r["model"] == m and r["lang"] == lg, d, t)
                cells.append(f"{b['auroc']:.3f} ({b['nf']}); {b['rec']}/{b['nf']} / {b['fno']}/{b['nr']}")
        print(f"| {j} | " + " | ".join(cells) + " |")
    print("\nretry loop on the test half: fixable failed turns caught at t; per 380 turns with half of the retries "
          "succeeding [E] = caught x 2 x 0.5; right turns given an extra step per 380 [E] = fno x 2")
    for j, (d, t, how) in judges.items():
        line = []
        for m in ("4b", "2b"):
            b = block(lambda r: not r["dev"] and r["model"] == m, d, t)
            line.append(f"{m.upper()} {b['fix']}/{b['nfix']} -> +{b['fix']} turns, {2 * b['fno']} extra steps")
        print(f"  {j}: " + "; ".join(line))
    san = ft["epochs"][ep]["sanity"], ft["epochs"]["0"]["sanity"]
    acc = lambda s: sum(max(range(len(x["probs"])), key=x["probs"].__getitem__) == x["gold"] for x in s)
    agree = sum(max(range(len(x["probs"])), key=x["probs"].__getitem__) == max(range(len(y["probs"])), key=y["probs"].__getitem__)
                for x, y in zip(*san))
    dp = sum(abs(x["probs"][x["gold"]] - y["probs"][y["gold"]]) for x, y in zip(*san)) / max(1, len(san[0]))
    print(f"\nsanity, {len(san[0])} non-ringzero decider questions (teacher answers): stock {acc(san[1])}/{len(san[1])}, "
          f"tuned {acc(san[0])}/{len(san[0])}, same top answer {agree}/{len(san[0])}, mean |delta P(teacher answer)| {dp:.3f}")
    print("\nper-epoch val AUROC: see log.jsonl")


if __name__ == "__main__":
    main()
