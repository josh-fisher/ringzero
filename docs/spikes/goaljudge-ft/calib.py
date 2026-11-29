#!/usr/bin/env python3
"""T105: threshold calibration of the tuned decider-0.8b (T103) on fresh in-OS traces, both directions.

  calib.py T97_STATES2.jsonl T98_STATES.jsonl SCORES_CAL.json SCORES_FT.json > res_cal.txt

T97 = the T97 test half (odd eids of goaljudge/states2.jsonl); T98 = the same odd-eid items run again on the T98
grammar build (t98_states.py). SCORES_CAL.json = score_cal.py on the merged model reloaded from disk; SCORES_FT.json
= T103's in-memory scores (reload check). Threshold rule as T101-T103 (analyze.thr_at): the largest threshold with at
most 5% false "no" on the right turns of the fitting set, per model. Metrics from analyze.py: recall = failed turns
judged "no", fno = right turns judged "no", fixable = failed turns the retry loop could fix.
"""
import json, math, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goaljudge"))
import analyze as A  # noqa: E402

MODELS = ("4b", "2b")


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def pc(k, n, ci=False):
    s = f"{k}/{n} = {100 * k / max(1, n):.0f}%"
    if ci:
        lo, hi = wilson(k, n); s += f" [{100 * lo:.0f}-{100 * hi:.0f}]"
    return s


def load(path, scores, odd_only):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if not odd_only or int(r["eid"].split("-")[1]) % 2]
    for r in rows:
        r["id"] = f"{r['model']}:{r['eid']}"
        r["p"] = scores[r["id"]]["c2"]
    return rows


def auc(rows):
    return A.auroc([1 - r["p"] for r in rows if not r["ok"]], [1 - r["p"] for r in rows if r["ok"]])


def apply(rows, t):
    tp, nf, fn, nr = A.at([r["p"] for r in rows], [r["ok"] for r in rows], t)
    fx = [r["p"] < t for r in rows if A.fixable(r)]
    return dict(rec=tp, nf=nf, fno=fn, nr=nr, fix=sum(fx), nfix=len(fx))


def fit(rows):
    return A.thr_at([r["p"] for r in rows], [r["ok"] for r in rows])


def main():
    a = sys.argv[1:]
    cal, ft = json.load(open(a[2])), json.load(open(a[3]))
    sets = {"T97": load(a[0], cal["t97"], True), "T98": load(a[1], cal["t98"], True)}
    sel = lambda s, m, lang=None: [r for r in sets[s] if r["model"] == m and (lang is None or r["lang"] == lang)]

    # 1. reload check: merged folder from disk vs T103's in-memory LoRA scores, T97 test half
    ep = str(ft["picked_epoch"]); mem = ft["epochs"][ep]["test"]
    print(f"reload check (merged model from disk vs T103 in-memory epoch {ep}, T97 test half):")
    for m in MODELS:
        rs = sel("T97", m)
        d = max(abs(r["p"] - mem[r["id"]]["c2"]) for r in rs)
        am = A.auroc([1 - mem[r["id"]]["c2"] for r in rs if not r["ok"]], [1 - mem[r["id"]]["c2"] for r in rs if r["ok"]])
        print(f"  {m.upper()}: AUROC reloaded {auc(rs):.3f}, in-memory {am:.3f}, max |dP| {d:.4f}, n {len(rs)} ({sum(not r['ok'] for r in rs)} failed)")

    # data overlap: same eid, same state text in both runs
    for m in MODELS:
        s97 = {r["eid"]: r for r in sel("T97", m)}
        s98 = sel("T98", m)
        same = sum(s97[r["eid"]]["state"] == r["state"] for r in s98 if r["eid"] in s97)
        flip = sum(s97[r["eid"]]["ok"] != r["ok"] for r in s98 if r["eid"] in s97)
        print(f"  {m.upper()} T98: {len(s98)} turns ({sum(not r['ok'] for r in s98)} failed); same eid in T97 {sum(r['eid'] in s97 for r in s98)}, "
              f"identical state {same}, verdict differs {flip}")

    # 2. thresholds and transfer
    print("\nAUROC (failed vs right turns)")
    for s in sets:
        print(f"  {s}: " + ", ".join(f"{m.upper()} {auc(sel(s, m)):.3f}" if sel(s, m) else f"{m.upper()} -" for m in MODELS))
    thr = {}
    print("\nthresholds (largest with <= 5% false no on the right turns of the fitting set, per model)")
    for s in sets:
        for m in MODELS:
            if sel(s, m):
                thr[s, m] = fit(sel(s, m)); print(f"  fit on {s} {m.upper()}: t = {thr[s, m]:.4f}")
    print("  T103 validation threshold: 0.036 (for reference)")

    print("\n| fit on | applied to | turns | recall [95% CI] | false no [95% CI] | fixable caught |")
    print("|---|---|---|---|---|---|")
    for fs, ts in (("T98", "T97"), ("T97", "T98"), ("T98", "T98"), ("T97", "T97")):
        for m in MODELS:
            if (fs, m) in thr and sel(ts, m):
                b = apply(sel(ts, m), thr[fs, m])
                tag = " (in-sample)" if fs == ts else ""
                print(f"| {fs} {m.upper()} (t {thr[fs, m]:.3f}) | {ts}{tag} | {m.upper()} | {pc(b['rec'], b['nf'], True)} | "
                      f"{pc(b['fno'], b['nr'], True)} | {b['fix']}/{b['nfix']} |")
    for ts in sets:
        for m in MODELS:
            if sel(ts, m):
                b = apply(sel(ts, m), 0.036)
                print(f"| T103 val (t 0.036) | {ts} | {m.upper()} | {pc(b['rec'], b['nf'], True)} | {pc(b['fno'], b['nr'], True)} | {b['fix']}/{b['nfix']} |")

    # the T98 turns whose state is not identical to the T97 one: the only part of T98 that is new data
    print("\nT98 turns whose state differs from the T97 run of the same item, at the T97-fitted threshold")
    for m in MODELS:
        s97 = {r["eid"]: r["state"] for r in sel("T97", m)}
        rs = [r for r in sel("T98", m) if s97.get(r["eid"]) != r["state"]]
        if rs and ("T97", m) in thr:
            b = apply(rs, thr["T97", m])
            print(f"  {m.upper()}: {len(rs)} turns ({b['nf']} failed), AUROC {auc(rs):.3f}, recall {pc(b['rec'], b['nf'], True)}, "
                  f"fno {pc(b['fno'], b['nr'], True)}")

    # 3. pooled: one threshold on the union of both runs (the candidate for a port), and a cross-model check
    print("\none threshold fitted on both runs together, per model; and the 4B threshold used on 2B turns and back")
    for m in MODELS:
        rs = sel("T97", m) + sel("T98", m)
        if not sel("T98", m):
            continue
        t = fit(rs)
        line = "; ".join(f"{s} {pc(apply(sel(s, m), t)['rec'], apply(sel(s, m), t)['nf'])} at fno {pc(apply(sel(s, m), t)['fno'], apply(sel(s, m), t)['nr'])}" for s in sets)
        print(f"  {m.upper()} pooled t = {t:.4f}: {line}")
    for fm, tm in (("4b", "2b"), ("2b", "4b")):
        for s in sets:
            if (s, fm) in thr and sel(s, tm):
                b = apply(sel(s, tm), thr[s, fm])
                print(f"  {s} {fm.upper()} t {thr[s, fm]:.3f} on {s} {tm.upper()} turns: recall {pc(b['rec'], b['nf'])}, fno {pc(b['fno'], b['nr'])}")

    # 4. language, at the T98-fitted threshold
    print("\nby language at the T98-fitted threshold: recall / false no")
    print("| set | 4B EN | 4B IT | 2B EN | 2B IT |")
    print("|---|---|---|---|---|")
    for s in sets:
        cells = []
        for m in MODELS:
            for lg in ("en", "it"):
                rs = sel(s, m, lg)
                if ("T98", m) not in thr or not rs:
                    cells.append("-"); continue
                b = apply(rs, thr["T98", m])
                cells.append(f"{b['rec']}/{b['nf']}, {b['fno']}/{b['nr']} (AUROC {auc(rs):.2f})")
        print(f"| {s} | " + " | ".join(cells) + " |")

    # 5. retry loop at the T98-fitted threshold, scaled to 380 turns [E]
    print("\nretry loop at the T98-fitted threshold: fixable failed turns caught; per 380 turns (x2) with half of the "
          "retries succeeding [E]; right turns given an extra step per 380 [E]")
    for s in sets:
        for m in MODELS:
            if ("T98", m) in thr and sel(s, m):
                b = apply(sel(s, m), thr["T98", m])
                print(f"  {s} {m.upper()}: fixable {b['fix']}/{b['nfix']} -> +{b['fix']} right turns per 380 [E] "
                      f"(+{100 * b['fix'] / 380:.1f} points), {2 * b['fno']} right turns with an extra step per 380 [E]")


if __name__ == "__main__":
    main()
