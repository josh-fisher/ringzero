#!/usr/bin/env python3
"""T101: metrics of every end-of-turn judge against the T97 rescore verdict, plus the retry-loop estimate.

  analyze.py STATES.jsonl SCORES.json [--label ok|goal_ok] [--json OUT.json]

Split: items with an even eid number are dev (pick the phrasing and the threshold), odd are test (report).
A judge gives P(goal reached); "no" = P below the threshold. Positive class = a failed turn (rescore outcome != ok).
Rule baselines: R1 = the message has an action verb and no state-changing tool ran; R2 = the same call (name and
arguments) twice, or the same tool three or more times; R1|R2.
"""
import json, math, re, sys

CHANGE = {"rm", "poweroff", "reboot", "forget", "set_setting", "remember", "write_file", "mkdir", "run_code", "run_wasm"}
DESTRUCTIVE = {"rm", "poweroff", "reboot", "forget", "write_file"}  # never retry after one of these ran
VERB = re.compile(
    r"\b(delete|remove|erase|wipe|write|save|store|create|make|mkdir|run|execute|exec|compute|calculate|remember|"
    r"forget|set|change|switch|turn|power|shut|reboot|restart|append|put|rename|copy|"
    r"cancella|elimina|rimuovi|svuota|scrivi|scrivere|salva|crea|esegui|calcola|ricorda|ricordati|memorizza|"
    r"dimentica|imposta|cambia|metti|spegni|spegnila|riavvia|riavviare|copia|annota)\b", re.I)


def rule_r1(r):
    return bool(VERB.search(r["text"])) and not any(c in CHANGE for c in r["calls"])


def rule_r2(r):
    ct = r["call_texts"]
    return len(set(ct)) < len(ct) or any(r["calls"].count(c) >= 3 for c in set(r["calls"]))


def auroc(pos, neg):  # P(score of a failed turn > score of a right turn), ties half
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def ece(p_ok, ok, bins=10):
    tot, e = len(p_ok), 0.0
    for b in range(bins):
        s = [(p, y) for p, y in zip(p_ok, ok) if b / bins <= p < (b + 1) / bins or (b == bins - 1 and p == 1.0)]
        if s:
            e += len(s) / tot * abs(sum(p for p, _ in s) / len(s) - sum(y for _, y in s) / len(s))
    return e


def thr_at(p_ok, ok, fno=0.05):
    """largest threshold whose false-'no' rate on right turns is <= fno (no = p < t)"""
    right = sorted(p for p, y in zip(p_ok, ok) if y)
    k = int(math.floor(fno * len(right)))  # at most k right turns below t
    return right[k] if k < len(right) else 1.0


def at(p_ok, ok, t):
    fail = [p for p, y in zip(p_ok, ok) if not y]
    right = [p for p, y in zip(p_ok, ok) if y]
    return (sum(p < t for p in fail), len(fail), sum(p < t for p in right), len(right))


def fixable(r):
    """a failed turn the loop could plausibly fix: a tool call was the right answer, it is reachable with one more
    step, and the safeguards allow a retry (no destructive call ran, no y/N declined)"""
    alts = [a for a in r["expect"].split("|") if a and a != "-"]
    return (not r["goal_ok"] and bool(alts) and r["outcome"] in ("wrong_tool", "missing_call", "seq_wrong", "bad_args")
            and not any(c in DESTRUCTIVE for c in r["calls"]) and not r["declined"])


def main():
    a = sys.argv[1:]
    rows = [json.loads(l) for l in open(a[0])]
    sc = json.load(open(a[1]))
    for r in rows:
        r["id"] = f"{r['model']}:{r['eid']}"
        if "--label" in a:
            r["ok"] = r[a[a.index("--label") + 1]]
        r["dev"] = int(r["eid"].split("-")[1]) % 2 == 0
        r["gated"] = bool(r["calls"]) or bool([x for x in r["expect"].split("|") if x and x != "-"])
    judges = {}
    for name, d in sc.items():
        for k in d[next(iter(d))]:
            if k.startswith("ntok") or k.endswith("_probs"):
                continue
            judges[f"{name}/{k}"] = {i: v[k] for i, v in d.items()}
    judges["rule/R1"] = {r["id"]: 0.0 if rule_r1(r) else 1.0 for r in rows}
    judges["rule/R2"] = {r["id"]: 0.0 if rule_r2(r) else 1.0 for r in rows}
    judges["rule/R1|R2"] = {r["id"]: 0.0 if rule_r1(r) or rule_r2(r) else 1.0 for r in rows}
    out = {}

    def block(sel, j, t):
        s = [r for r in rows if sel(r)]
        p = [judges[j][r["id"]] for r in s]; y = [r["ok"] for r in s]
        tp, nf, fn, nr = at(p, y, t)
        tp5, _, fn5, _ = at(p, y, 0.5)
        fx = [judges[j][r["id"]] < t for r in s if fixable(r)]
        to = thr_at(p, y) if not j.startswith("rule") else 0.5  # oracle: threshold fitted on this very slice
        tpo, _, fno_o, _ = at(p, y, to)
        return dict(n=len(s), fail=nf, fix=(sum(fx), len(fx)), rec_o=(tpo, nf), fno_o=(fno_o, nr), auroc=auroc([1 - x for x, o in zip(p, y) if not o], [1 - x for x, o in zip(p, y) if o]),
                    ece=ece(p, y), rec05=(tp5, nf), fno05=(fn5, nr), t=t, rec_t=(tp, nf), fno_t=(fn, nr))

    print("dev pick (both models' dev turns): AUROC and recall at <= 5% false-no, threshold fitted on dev")
    for j in judges:
        dv = [r for r in rows if r["dev"]]
        p = [judges[j][r["id"]] for r in dv]; y = [r["ok"] for r in dv]
        t = thr_at(p, y) if not j.startswith("rule") else 0.5
        b = block(lambda r: r["dev"], j, t)
        out.setdefault(j, {})["thr"] = t
        out[j]["dev_auroc"] = block(lambda r: r["dev"], j, t)["auroc"]
        print(f"  {j:24} AUROC {b['auroc']:.3f}  recall {b['rec_t'][0]}/{b['rec_t'][1]}  false-no {b['fno_t'][0]}/{b['fno_t'][1]}  t={t:.3f}")
    for scope, ssel in (("all turns", lambda r: True), ("gated turns (calls made or a task)", lambda r: r["gated"])):
        print(f"\nTEST half, {scope}; threshold from dev; recall = failed turns flagged; fno = right turns flagged")
        print("| judge | model | n (failed) | AUROC | ECE | recall @0.5 | false-no @0.5 | recall @dev t | false-no @dev t | fixable caught @dev t | IT recall / fno | EN recall / fno |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for j in judges:
            t = out[j]["thr"]
            for m in ("4b", "2b"):
                b = block(lambda r: not r["dev"] and r["model"] == m and ssel(r), j, t)
                it = block(lambda r: not r["dev"] and r["model"] == m and ssel(r) and r["lang"] == "it", j, t)
                en = block(lambda r: not r["dev"] and r["model"] == m and ssel(r) and r["lang"] == "en", j, t)
                f = lambda x: f"{x[0]}/{x[1]}"
                print(f"| {j} | {m} | {b['n']} ({b['fail']}) | {b['auroc']:.3f} | {b['ece']:.3f} | {f(b['rec05'])} | {f(b['fno05'])} | "
                      f"{f(b['rec_t'])} | {f(b['fno_t'])} | {f(b['fix'])} | {f(it['rec_t'])} / {f(it['fno_t'])} | {f(en['rec_t'])} / {f(en['fno_t'])} |")
                out[j].setdefault(scope, {})[m] = dict(all=b, it=it, en=en)
    # AUROC by language on all turns (both halves): the IT/EN gap with more n
    print("\nAUROC by language, all 380 turns per model (dev and test together)")
    for j in judges:
        line = []
        for m in ("4b", "2b"):
            for lg in ("en", "it"):
                b = block(lambda r: r["model"] == m and r["lang"] == lg, j, 0.5)
                line.append(f"{m} {lg} {b['auroc']:.3f} ({b['fail']})")
                out[j].setdefault("lang_auroc", {})[f"{m}_{lg}"] = b["auroc"]
        print(f"  {j:24} " + "  ".join(line))
    # the loop: fixable failed turns, and what a judge at its dev threshold catches of them
    print("\nretry loop estimate (all 380 turns per model; gated turns only are asked)")
    for m in ("4b", "2b"):
        s = [r for r in rows if r["model"] == m]
        fx = [r for r in s if fixable(r)]
        print(f"  {m}: failed {sum(not r['ok'] for r in s)}, fixable {len(fx)}: "
              + ", ".join(sorted({r['outcome'] for r in fx})) + "; gated turns " + str(sum(r["gated"] for r in s)))
        out.setdefault("_loop", {})[m] = dict(failed=sum(not r["ok"] for r in s), fixable=[r["eid"] for r in fx],
                                               gated=sum(r["gated"] for r in s))
    # compact: per family the phrasing with the best dev AUROC, test half
    print("\npicked phrasing per judge (best dev AUROC), TEST half, all turns: AUROC, ECE, recall / false-no at the dev "
          "threshold, recall / false-no at the test-fitted <= 5% threshold (oracle), fixable failed turns caught")
    fam = {}
    for j in judges:
        f = j.split("/")[0]
        if f == "rule":
            fam[j] = j
        elif f not in fam or out[j]["dev_auroc"] > out[fam[f]]["dev_auroc"]:
            fam[f] = j
    for f, j in fam.items():
        for m in ("4b", "2b"):
            b = out[j]["all turns"][m]["all"]
            g = lambda x: f"{x[0]}/{x[1]} = {100 * x[0] / max(1, x[1]):.0f}%"
            print(f"| {j} | {m} | {b['auroc']:.3f} | {b['ece']:.3f} | {g(b['rec_t'])} / {g(b['fno_t'])} | {g(b['rec_o'])} / {g(b['fno_o'])} | {g(b['fix'])} |")
    if "--json" in a:
        json.dump(out, open(a[a.index("--json") + 1], "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
