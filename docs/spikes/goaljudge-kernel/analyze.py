#!/usr/bin/env python3
"""T109: judge on vs off in-OS, EVAL v2 fast, one model per call.

  analyze.py MODEL OFF_DIR,OFF_DIR2 ON_DIR,ON_DIR2      (run folders holding eval.json, e.g. build/t95/4b-fast-0)

Scored as `ds2eval.py rescore` (current labels by item id). Reports fully right off / on with the paired difference
and a 95% bootstrap interval over items, the judged turns, the verdicts, extra tool calls after a hint, judge time per
judged turn, the false "no" disturbances (turns right with judge off that the judge flagged), and EN / IT."""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RZ = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(RZ, "tools", "toolds2"))
sys.path.insert(0, os.path.join(RZ, "tools"))
import ds2eval as E  # noqa: E402

VERD = re.compile(r"^\[judge\] P\(goal reached\) ([\d.]+) (>=|<) ([\d.]+): ([a-z ]+) \(.*\), (\d+) tok, (\d+)\.(\d+) s", re.M)


def load(dirs):
    d = os.path.join(RZ, "docs", "spikes", "toolds2")
    cur = {i["eid"]: i for i in E.items([os.path.join(d, "eval_test.jsonl"), os.path.join(d, "eval_dev.jsonl")])}
    rows = {}
    for p in dirs.split(","):
        for r in json.load(open(os.path.join(p, "eval.json")))["results"]["ds2"]:
            eid = r["item"]["eid"]
            if eid in cur:
                it = cur[eid]
                rows[eid] = dict(item=it, out=r["out"], secs=r.get("secs"), **E.judge(it, r["out"]))
    return rows


def last_turn(out):
    return out.split(E.TURN)[-1]


def judge_info(out):
    t = last_turn(out)
    m = VERD.search(t)
    if not m:
        return None
    hint = m.group(2) == "<"
    after = t[t.find("[judge] not done yet"):] if hint else ""
    return dict(p=float(m.group(1)), no=hint, why=m.group(4), tok=int(m.group(5)),
                s=int(m.group(6)) + int(m.group(7)) / 1000, extra=len(re.findall(r"^\[tool\] [a-z_]+\(", after, re.M)),
                repeat="already ran in this turn" in after)


def boot_ci(pairs, n=10000, seed=1):
    rng = random.Random(seed)
    ds = []
    for _ in range(n):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        ds.append(sum(b - a for a, b in s) / len(s))
    ds.sort()
    return ds[int(0.025 * n)], ds[int(0.975 * n)]


def main():
    model, off_d, on_d = sys.argv[1:4]
    off, on = load(off_d), load(on_d)
    ids = sorted(set(off) & set(on))
    pct = lambda a, n: f"{a}/{n} = {100 * a / n:.1f}%"
    print(f"{model}: {len(ids)} items in both runs (off {len(off)}, on {len(on)})")
    for name, sel in (("all", lambda i: True), ("en", lambda i: off[i]["item"]["lang"] == "en"),
                      ("it", lambda i: off[i]["item"]["lang"] == "it")):
        s = [i for i in ids if sel(i)]
        a = sum(off[i]["outcome"] == "ok" for i in s); b = sum(on[i]["outcome"] == "ok" for i in s)
        pairs = [(off[i]["outcome"] == "ok", on[i]["outcome"] == "ok") for i in s]
        lo, hi = boot_ci(pairs)
        gain = sum(1 for x, y in pairs if y and not x); loss = sum(1 for x, y in pairs if x and not y)
        print(f"  {name}: fully right off {pct(a, len(s))}, on {pct(b, len(s))}, delta {100 * (b - a) / len(s):+.1f} points "
              f"[95% CI {100 * lo:+.1f} to {100 * hi:+.1f}], fixed {gain}, broken {loss}")
    J = {i: judge_info(on[i]["out"]) for i in ids}
    jd = [i for i in ids if J[i]]
    no = [i for i in jd if J[i]["no"]]
    print(f"  judged turns {len(jd)}/{len(ids)}, not done {len(no)}; skipped lines "
          f"{sum('[judge] skipped' in last_turn(on[i]['out']) for i in ids)}")
    if jd:
        ts = sorted(J[i]["s"] for i in jd); tk = sorted(J[i]["tok"] for i in jd)
        print(f"  judge time per judged turn: mean {sum(ts) / len(ts):.2f} s, median {ts[len(ts) // 2]:.2f} s, p90 "
              f"{ts[int(0.9 * len(ts))]:.2f} s, max {ts[-1]:.2f} s; state tokens mean {sum(tk) / len(tk):.0f}, max {tk[-1]}")
    if no:
        ex = [J[i]["extra"] for i in no]
        print(f"  extra tool calls after a hint: {sum(ex)} on {len(no)} hinted turns (mean {sum(ex) / len(no):.2f}), "
              f"per item {sum(ex) / len(ids):.3f}; repeated call stopped {sum(J[i]['repeat'] for i in no)}")
        dt = [(on[i]["secs"] or 0) - (off[i]["secs"] or 0) for i in no]
        print(f"  wall time of a hinted turn vs judge off: +{sum(dt) / len(dt):.1f} s mean")
        for k in ("not run yet", "wrong tool", "looping"):
            s = [i for i in no if J[i]["why"] == k]
            if s:
                print(f"    hint '{k}': {len(s)}, off ok {sum(off[i]['outcome'] == 'ok' for i in s)}, on ok "
                      f"{sum(on[i]['outcome'] == 'ok' for i in s)}")
    # false no: right with judge off, flagged with judge on
    fno = [i for i in no if off[i]["outcome"] == "ok"]
    tno = [i for i in no if off[i]["outcome"] != "ok"]
    okj = [i for i in jd if off[i]["outcome"] == "ok"]; badj = [i for i in jd if off[i]["outcome"] != "ok"]
    print(f"  flagged: {len(tno)} of {len(badj)} judged turns that were wrong with judge off (recall), "
          f"{len(fno)} of {len(okj)} that were right (false no)")
    print(f"  false-no turns broken by the retry: {sum(on[i]['outcome'] != 'ok' for i in fno)} of {len(fno)}; "
          f"caught turns fixed: {sum(on[i]['outcome'] == 'ok' for i in tno)} of {len(tno)}")
    for lang in ("en", "it"):
        s = [i for i in jd if off[i]["item"]["lang"] == lang]
        b = [i for i in s if off[i]["outcome"] != "ok"]; g = [i for i in s if off[i]["outcome"] == "ok"]
        print(f"    {lang}: recall {sum(J[i]['no'] for i in b)}/{len(b)}, false no {sum(J[i]['no'] for i in g)}/{len(g)}")
    for i in no:
        print(f"    {i} {off[i]['item']['lang']} off={off[i]['outcome']} on={on[i]['outcome']} P={J[i]['p']:.3f} "
              f"{J[i]['why']} extra={J[i]['extra']}: {off[i]['item']['text'][:70]}")


if __name__ == "__main__":
    main()
