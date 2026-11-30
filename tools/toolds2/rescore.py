#!/usr/bin/env python3
"""T97: score raw EVAL v2 outputs again, optionally against new labels, with Wilson CIs per metric.

  rescore.py RAW.json [--labels FILE[,FILE]] [--json OUT.json]

RAW.json: the raw rows of a run (`{"results": [{"item": ..., "out": ...}, ...]}`, as docs/spikes/toolds2-baseline/
keeps them; chunk files of tooleval.py `{"results": {"ds2": [...]}}` are read too). --labels: EVAL files whose item
with the same eid replaces the stored item (the T96 label cleanup); items with no new label keep the stored one.
Scoring is ds2eval.judge (tooleval300's judge plus wrong_answer) on each row."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2eval as E  # noqa: E402
from tooleval300 import pct  # noqa: E402


def load(paths):
    rows = []
    for p in paths:
        d = json.load(open(p))["results"]
        rows += d["ds2"] if isinstance(d, dict) else d
    return [{"item": r["item"], "out": r["out"]} for r in rows]


def score(rows, labels=None):
    new = {}
    for f in labels or []:
        new.update({i["eid"]: i for i in (json.loads(l) for l in open(f) if l.strip())})
    for r in rows:
        r["item"] = new.get(r["item"]["eid"], r["item"])
        r.update(E.judge(r["item"], r["out"]))
    return rows


def metrics(rows):
    m = {}
    def k(name, sel, ok):
        s = [r for r in rows if sel(r)]
        m[name] = (sum(ok(r) for r in s), len(s))
    k("first call right", lambda r: True, lambda r: r["first_right"])
    k("fully right", lambda r: True, lambda r: r["outcome"] == "ok")
    k("turn outcome right (T116)", lambda r: True, lambda r: r["turn_right"])
    k("turn outcome right, reads tolerated on no-call items", lambda r: True, lambda r: r["turn_right_reads"])
    k("exact args (right tool, item has rules)", lambda r: r["args_exact"] is not None, lambda r: r["args_exact"])
    k("malformed first call (outcome)", lambda r: True, lambda r: r["outcome"] == "malformed")
    k("any malformed call or schema error in the turn", lambda r: True, lambda r: r["bad"] > 0)
    k("no-call items: right with no call", lambda r: r["item"]["expect"] == "", lambda r: r["outcome"] == "ok")
    k("no-call or call items ('-'): right", lambda r: "-" in r["item"]["expect"].split("|"), lambda r: r["outcome"] == "ok")
    k("ask_user: no call", lambda r: r["item"]["cls"] == "ask_user", lambda r: not r["calls"])
    k("answer_has items: right answer text", lambda r: bool(r["item"].get("answer_has")) and not r["calls"],
      lambda r: r["outcome"] != "wrong_answer")
    k("multi-turn items (ctx): scored turn first call right", lambda r: bool(r["item"]["ctx"]), lambda r: r["first_right"])
    k("multi-turn items (ctx): fully right", lambda r: bool(r["item"]["ctx"]), lambda r: r["outcome"] == "ok")
    ctx = [r for r in rows if r["item"]["ctx"]]
    m["earlier turns made the scripted first call"] = (sum(r["ctx_as_scripted"] for r in ctx), sum(len(r["item"]["ctx"]) for r in ctx))
    k("multi-step and chained: later calls right (first right)", lambda r: bool(r["item"].get("seq")) and r["outcome"] in ("ok", "seq_wrong"),
      lambda r: r["outcome"] == "ok")
    k("declined turns: y/N handled right", lambda r: r["declined"] > 0, lambda r: not r["yn_wrong"])
    k("all turns: y/N handling right", lambda r: True, lambda r: not r["yn_wrong"])
    return m


def main():
    a = sys.argv[1:]
    labels = a[a.index("--labels") + 1].split(",") if "--labels" in a else None
    out = a[a.index("--json") + 1] if "--json" in a else None
    raw = [p for i, p in enumerate(a) if not p.startswith("--") and (i == 0 or a[i - 1] not in ("--labels", "--json"))]
    rows = score(load(raw), labels)
    for name, (x, n) in metrics(rows).items():
        print(f"{name}: {pct(x, n)}")
    by = {}
    for r in rows:
        by.setdefault(r["item"]["cls"], []).append(r)
    print("\n| class | n | first call right [95% CI] | fully right [95% CI] | " + " | ".join(E.OUTCOMES[1:]) + " | exact args |")
    print("|---|---:|---|---|" + "---:|" * (len(E.OUTCOMES) - 1) + "---|")
    for c in sorted(by):
        rs = by[c]
        ax = [r for r in rs if r["args_exact"] is not None]
        print(f"| {c} | {len(rs)} | {pct(sum(r['first_right'] for r in rs), len(rs))} | {pct(sum(r['outcome'] == 'ok' for r in rs), len(rs))} | "
              + " | ".join(str(sum(r["outcome"] == o for r in rs)) for o in E.OUTCOMES[1:]) + f" | {sum(r['args_exact'] for r in ax)}/{len(ax)} |")
    for k, f in (("src", lambda r: r["item"]["src"]), ("lang", lambda r: r["item"]["lang"])):
        for v in sorted({f(r) for r in rows}):
            s = [r for r in rows if f(r) == v]
            print(f"{k} {v}: first call right {pct(sum(r['first_right'] for r in s), len(s))}, fully right {pct(sum(r['outcome'] == 'ok' for r in s), len(s))}")
    cells = {}
    for r in rows:
        if r["outcome"] != "ok":
            cells.setdefault((r["outcome"], r["item"]["cls"]), []).append(r)
    print("\nfailure cells (outcome, class), largest first:")
    for (o, c), rs in sorted(cells.items(), key=lambda x: -len(x[1])):
        print(f"  {len(rs):3} {o:12} {c}")
        for r in rs[:3]:
            print(f"        {r['item']['eid']} {r['item']['text'][:90]!r} expect={r['item']['expect']!r} -> {r['calls'][:3]} "
                  f"{json.dumps(r['first_args'], ensure_ascii=False)[:90]}")
    if out:
        json.dump({"metrics": metrics(rows), "results": rows}, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
