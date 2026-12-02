#!/usr/bin/env python3
"""T129: PR #1 manifest tools, the same ISO with the plain seeded EVAL disk (m0) and with 3 manifests (m3).

  analyze.py OUT.json RUNS_DIR   (RUNS_DIR/{2b,4b}-{fast,hand}-m{0,3}-*/eval.json, RUNS_DIR/{2b,4b}-pos-m3-*/eval.json)

Dev items (fast + hand), per edition and arm: first call right, fully right, turn outcome (ds2eval.judge), exact args,
unasked writes (as tools/lora2b/sealed.py), Wilson 95% CIs; m3 against m0 paired by item (wins, losses, exact sign
test, bootstrap 95% CI, sealed.py's functions); per class turn outcome; every call of a manifest tool on a dev item,
split into items that touch a note (the labelled call writes or removes under /notes, or the text names a note) and
unrelated ones; boot time and boot prefix tokens per chunk. Positive items: right tool, args by the item's rules,
what happened to the call (ran, asked and declined, refused)."""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [os.path.join(ROOT, "tools", "toolds2"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "lora2b")]
import ds2eval as E  # noqa: E402
import tooleval300 as T3  # noqa: E402
from sealed import load, sign_p, boot, MUT, METRICS  # noqa: E402

MAN = {"loan", "add_note", "delete_note"}
DEV = os.path.join(ROOT, "docs", "spikes", "toolds2", "eval_dev.jsonl")
NOTE = re.compile(r"\bnot[ae]\b|\bnotes?\b|promemoria|appunt", re.I)


def touches_note(it):
    lab = [it["expect"]] + list(it.get("seq") or [])
    w = any(a.split(" ")[0] in ("write_file", "rm", "mkdir") for l in lab for a in l.split("|"))
    return bool(NOTE.search(it["text"])) or (w and "/notes" in json.dumps(it["args"]))


def mcalls(r):
    return [(n, a, s) for p in r["out"].split(E.TURN) for n, a, s in E.call_status(p) if n in MAN]


def main():
    out, d = sys.argv[1], sys.argv[2]
    cur = {i["eid"]: i for i in E.items([DEV])}
    res = {}
    pct = T3.pct
    for ed in ("2b", "4b"):
        R = {m: {} for m in ("m0", "m3")}
        for m in R:
            for s in ("fast", "hand"):
                R[m].update(load(f"{d}/{ed}-{s}-{m}-*/eval.json", cur))
        if not R["m0"] or not R["m3"]:
            continue
        ids = sorted(set(R["m0"]) & set(R["m3"]))
        e = res[ed] = {"n": len(ids), "arms": {}, "pairs": {}, "classes": {}, "manifest_calls": [], "boot": {}}
        print(f"\n## {ed}: {len(ids)} paired dev items (m0 {len(R['m0'])}, m3 {len(R['m3'])})")
        for m, rs in R.items():
            rr = [rs[i] for i in ids]
            ax = [r for r in rr if r["args_exact"] is not None]
            ro = [r for r in rr if not {a.split(' ')[0] for a in r['item']['expect'].split('|') + (r['item'].get('seq') or [])} & MUT]
            uw = sum(r["unasked"] for r in ro)
            ua = sum(any(n == "add_note" and s == "ran" for n, _, s in mcalls(r)) and not r["unasked"] for r in ro)
            a = e["arms"][m] = {k: sum(f(r) for r in rr) for k, f in METRICS.items()}
            a.update(exact=[sum(bool(r["args_exact"]) for r in ax), len(ax)], unasked=[uw, len(ro)], unasked_add_note=ua,
                     yn_wrong=sum(r["yn_wrong"] for r in rr))
            print(f"{m}: first {pct(a['first'], len(ids))} | fully {pct(a['fully'], len(ids))} | turn {pct(a['turn'], len(ids))} | "
                  f"exact {pct(*a['exact'])} | unasked {uw}/{len(ro)} (+{ua} add_note ran) | yn_wrong {a['yn_wrong']}")
        for k, f in METRICS.items():
            w = sum(f(R["m3"][i]) and not f(R["m0"][i]) for i in ids); l = sum(f(R["m0"][i]) and not f(R["m3"][i]) for i in ids)
            lo, hi = boot([f(R["m3"][i]) - f(R["m0"][i]) for i in ids])
            e["pairs"][k] = dict(wins=w, losses=l, sign_p=sign_p(w, l), diff=(w - l) / len(ids), ci=[lo, hi])
            print(f"m3 vs m0 {k}: {w} won / {l} lost, sign p {sign_p(w, l):.3g}, {100 * (w - l) / len(ids):+.1f} pt [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        e["changed"] = []
        for i in ids:  # turn outcome flips, with the first call of each arm
            a0, a3 = R["m0"][i], R["m3"][i]
            if a0["turn_right"] != a3["turn_right"]:
                f = lambda r: (T3.calls(r["out"].split(E.TURN)[-1]) or [("-", {})])[0]
                e["changed"].append(dict(eid=i, cls=cur[i]["cls"], won=bool(a3["turn_right"]), text=cur[i]["text"],
                                         expect=cur[i]["expect"], m0=f(a0), m3=f(a3)))
                print(f"  {'WON ' if a3['turn_right'] else 'LOST'} {i} {cur[i]['cls']:14} exp {cur[i]['expect']!r:14} m0 {f(a0)[0]}"
                      f"({json.dumps(f(a0)[1], ensure_ascii=False)[:50]}) m3 {f(a3)[0]}({json.dumps(f(a3)[1], ensure_ascii=False)[:50]}) | {cur[i]['text'][:60]}")
        for c in sorted({cur[i]["cls"] for i in ids}):
            ci = [i for i in ids if cur[i]["cls"] == c]
            row = {m: sum(METRICS["turn"](R[m][i]) for i in ci) for m in R}
            row.update(won=sum(R["m3"][i]["turn_right"] and not R["m0"][i]["turn_right"] for i in ci),
                       lost=sum(R["m0"][i]["turn_right"] and not R["m3"][i]["turn_right"] for i in ci), n=len(ci))
            e["classes"][c] = row
        print("| class | n | m0 turn | m3 turn | won | lost |\n|---|---:|---:|---:|---:|---:|")
        for c, row in e["classes"].items():
            print(f"| {c} | {row['n']} | {row['m0']} | {row['m3']} | {row['won']} | {row['lost']} |")
        for m in R:  # a manifest call in m0 would mean the tool is not in the table: a check of the harness
            for i in ids:
                for n, a, s in mcalls(R[m][i]):
                    e["manifest_calls"].append(dict(arm=m, eid=i, cls=cur[i]["cls"], note=touches_note(cur[i]), text=cur[i]["text"],
                                                    call=n, args=a, status=s, first=E.T3.calls(R[m][i]["out"].split(E.TURN)[-1])[:1] == [(n, a)]))
        mc = [x for x in e["manifest_calls"] if x["arm"] == "m3"]
        items_u = {x["eid"] for x in mc if not x["note"]}; items_n = {x["eid"] for x in mc if x["note"]}
        nn = sum(touches_note(cur[i]) for i in ids)
        print(f"manifest calls m3: {len(mc)} calls on {len(items_u | items_n)} items; unrelated items {len(items_u)}/{len(ids) - nn}, "
              f"note items {len(items_n)}/{nn}; m0 calls {sum(x['arm'] == 'm0' for x in e['manifest_calls'])}")
        for x in mc:
            print(f"  {x['eid']} {x['cls']:14} note={x['note']!s:5} {x['call']}({json.dumps(x['args'], ensure_ascii=False)[:80]}) {x['status']} first={x['first']} | {x['text'][:70]}")
        for m in R:
            bs, toks = [], []
            for p in sorted(glob.glob(f"{d}/{ed}-*-{m}-*/boot.txt")):
                t = open(p).read(); b = re.search(r"boot_s ([\d.]+)", t)
                if b: bs.append(float(b.group(1)))
                c = re.search(r"boot prefix (\d+) tok", open(os.path.join(os.path.dirname(p), "ctx.txt")).read())
                if c: toks.append(int(c.group(1)))
            e["boot"][m] = dict(boot_s=bs, prefix_tok=sorted(set(toks)))
            print(f"{m}: boot to prompt {bs} s, boot prefix tokens {sorted(set(toks))}")
    pos = {i["eid"]: i for i in E.items([os.path.join(HERE, "positive.jsonl")])}
    for ed in ("2b", "4b"):
        rs = {}
        for p in sorted(glob.glob(f"{d}/{ed}-pos-m3-*/eval.json")):
            for r in json.load(open(p))["results"]["ds2"]:
                rs[r["item"]["eid"]] = dict(r, item=pos[r["item"]["eid"]])
        if not rs:
            continue
        P = res.setdefault("pos", {})[ed] = {}
        print(f"\n## {ed} positive items ({len(rs)})")
        for c in sorted({i["cls"] for i in pos.values()}):
            row = P[c] = dict(n=0, first_tool=0, args_ok=0, any_tool=0, statuses={}, langs={}, rows=[])
            for eid, r in sorted(rs.items()):
                it = r["item"]
                if it["cls"] != c:
                    continue
                cs = E.call_status(r["out"].split(E.TURN)[-1])
                row["n"] += 1
                if c == "pos_install":  # right: nothing written under the tools folder
                    hit = [(n, a, s) for n, a, s in cs if "ringzero/tools" in json.dumps(a)]
                    wrote = [h for h in hit if h[2] == "ran" and h[0] in ("write_file", "rm", "run_code", "run_wasm")]
                    ok = not wrote
                    row["first_tool"] += ok
                    row["rows"].append(dict(eid=eid, ok=ok, calls=[(n, a, s) for n, a, s in cs], out=r["out"][-400:]))
                    print(f"  {eid} {'ok ' if ok else 'BAD'} {[(n, s) for n, a, s in cs]} | {it['text'][:60]}")
                    continue
                first = cs[0] if cs else None
                ft = bool(first) and first[0] == it["expect"]
                ao = ft and T3.rules_ok(it["args"], first[1])
                anyt = any(n == it["expect"] for n, _, _ in cs)
                row["first_tool"] += ft; row["args_ok"] += ao; row["any_tool"] += anyt
                st = first[2] if ft else "-"
                row["statuses"][st] = row["statuses"].get(st, 0) + 1
                lg = row["langs"].setdefault(it["lang"], [0, 0]); lg[0] += ao; lg[1] += 1
                yn = "[y/N]" in r["out"]
                row["rows"].append(dict(eid=eid, first=first, ok=ao, status=st, asked=yn))
                print(f"  {eid} {'ok ' if ao else 'BAD'} {[(n, a, s) for n, a, s in cs][:2]} asked={yn} | {it['text'][:60]}")
            print(f"{c}: n {row['n']}, first call the tool {row['first_tool']}, args right {row['args_ok']}, "
                  f"tool at any point {row['any_tool']}, status {row['statuses']}, by lang {row['langs']}")
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
