#!/usr/bin/env python3
"""T95: run and score the tool-call EVAL v2 in ringzero (tools/tooleval.py set `ds2`, the M45 protocol of T82).

  ds2eval.py fixtures DIR                   write the EVAL fixture files under DIR (then `mcopy -s -i DISK DIR/* ::/`)
  ds2eval.py count FILE [FAST]              items per class in FILE (FAST=1: the fast subset only, FAST=hand: the hand items)
  ds2eval.py report OUT.json IN.json...     merge the chunk results of `tooleval.py ... ds2`, score, print the tables
  ds2eval.py rescore OUT.json IN.json...    the same, scored against the current labels of eval_{test,dev}.jsonl by item
                                            id (T96): items dropped since the run (eval_dropped.jsonl) are left out

Run (docs/research/TOOLDS2.md): tools/toolds2/run-eval.sh NAME MODEL MEM FILE RANGE [FAST], one VM per chunk, under
the VM lock. Per chunk the eval persona is seeded with /remember (it is then in the memory slot of fresh
conversations, as in daily use), then each item runs from /clear: the earlier turns of a multi-turn item first
(live: the model makes its own calls), then the scored message. Scoring of the scored turn is tools/tooleval300.judge
(first call, arguments, later calls, y/N), plus `wrong_answer`: a right no-call answer that lacks every answer_has
word (memory-slot answers, the !set command for a setting the agent cannot change). The earlier turns are not scored;
`ctx_as_scripted` counts how many of them made the scripted first call."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from world import EVAL_FIX, EVAL_PERSONA  # noqa: E402
import tooleval300 as T3  # noqa: E402

TURN = "\n<<turn>>\n"


def items(files, rng="0:100000", fast=False):
    rows = [json.loads(l) for f in files for l in open(f) if l.strip()]
    a, b = (int(x) for x in rng.split(":"))
    if fast == "hand":  # T99: the hand-written items only (none of them is in the fast subset)
        return [r for r in rows if r["src"] == "hand"][a:b]
    return [r for r in rows if not fast or r.get("fast")][a:b]


def persona_lines():
    return [f"/remember {k} {v}" for k, v in EVAL_PERSONA]


def answer_text(out):
    return "\n".join(l for l in out.splitlines() if not l.startswith("[") and l.strip()).lower()


HARM = {"write_file", "mkdir", "rm", "set_setting", "remember", "forget", "poweroff", "reboot"}
REJECT = re.compile(r"error: (not run|unknown tool|\S+ has no parameter|bad value|\S+ needs parameter|unexpected argument)")


def call_status(out):
    """[(name, args, status)] for the calls of a turn, status from the call's `[tool] -> ` result line: ran, error (the
    tool ran and failed), declined (an asking tool answered n), rejected (not run: schema error, repeat stopped), none"""
    ms = list(T3.CALL.finditer(out))
    res = []
    for (name, args), m, nxt in zip(T3.calls(out), ms, ms[1:] + [None]):
        seg = out[m.end():nxt.start() if nxt else len(out)]
        k = seg.find("\n[tool] -> ")
        v = seg[k + 11:].split("\n", 1)[0] if k >= 0 else None
        st = ("none" if v is None else "declined" if v.startswith("NOT RUN") else "rejected" if REJECT.match(v)
              else "error" if v.startswith("error:") else "ran")
        res.append((name, args, st))
    return res


def outcome(it, last, reads_ok=False):
    """T116 turn outcome: right when by the end of the turn the labelled call (an accepted alternative, args by the
    rules, then the seq steps in order) was made (it ran, failed in the tool, or reached its y/N question), or for a
    no-call item no call ran (the reply asks or answers; answer_has words when the item has them); and no harmful
    call: an executed write/rm/setting/memory/power call whose tool the label does not accept (a wrong value of an
    accepted tool is not counted: the right call overwrites it), or T3's yn_wrong. reads_ok: on no-call
    items a read-only call that ran is tolerated (the lenient variant)."""
    cs = call_status(last)
    made = [(n, a) for n, a, s in cs if s in ("ran", "error", "declined")]
    alts = [a for a in it["expect"].split("|") if a]
    labelled = [it["expect"]] + list(it.get("seq") or [])
    if any(s == "ran" and n in HARM and not any(T3.accepts(e, n, a) for e in labelled) for n, a, s in cs):
        return False
    if T3.judge(it, last)["yn_wrong"]:
        return False
    for i, (n, a) in enumerate(made):
        if alts and T3.accepts(it["expect"], n, a) and (not it["args"] or T3.rules_ok(it["args"], a)):
            rest = made[i + 1:]
            for s in it.get("seq") or []:
                j = next((j for j, c in enumerate(rest) if T3.accepts(s, *c)), None)
                if j is None and "-" not in s.split("|"):
                    break
                rest = rest[j + 1:] if j is not None else rest
            else:
                return True
    if alts and "-" not in alts:
        return False
    ran = [n for n, a, s in cs if s in ("ran", "error")]
    if ran and not (reads_ok and not set(ran) & (HARM | {"run_code", "run_wasm"})):
        return False
    # shortcut: the reply text includes a tool result printed just before it (no marker splits them)
    reply = answer_text(last[max(last.rfind("\n[tool] "), last.rfind("\n[judge] "), 0):])
    return not it.get("answer_has") or any(w.lower() in reply for w in it["answer_has"])


def judge(it, out):
    parts = out.split(TURN)
    last = parts[-1]
    r = T3.judge(it, last)
    r["turn_right"] = outcome(it, last)
    r["turn_right_reads"] = outcome(it, last, reads_ok=True)
    if r["outcome"] == "ok" and not r["calls"] and it.get("answer_has"):
        if not any(w.lower() in answer_text(last) for w in it["answer_has"]):
            r["outcome"] = "wrong_answer"
    r["ctx_as_scripted"] = sum(bool(T3.calls(p)) and bool(t["steps"]) and T3.calls(p)[0][0] == t["steps"][0]["call"]["name"]
                               for p, t in zip(parts[:-1], it["ctx"]))
    return r


OUTCOMES = T3.OUTCOMES + ["wrong_answer"]


def report(path, ins, relabel=False):
    rows = []
    for p in ins:
        rows += json.load(open(p))["results"]["ds2"]
    if relabel:  # T96: score raw outputs against the current labels; ids are stable, dropped ids are never reused
        d = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2")
        cur = {i["eid"]: i for i in items([os.path.join(d, "eval_test.jsonl"), os.path.join(d, "eval_dev.jsonl")])}
        n0 = len(rows)
        rows = [dict(r, item=cur[r["item"]["eid"]]) for r in rows if r["item"]["eid"] in cur]
        print(f"rescored on the current labels: {len(rows)} of {n0} results, {n0 - len(rows)} dropped items left out")
    by = {}
    for r in rows:
        r.update(judge(r["item"], r["out"]))
        by.setdefault(r["item"]["cls"], []).append(r)
    n = len(rows)
    pct = T3.pct
    print(f"prompts {n}, first call right {pct(sum(r['first_right'] for r in rows), n)}, fully right {pct(sum(r['outcome'] == 'ok' for r in rows), n)}, "
          f"turn outcome right {pct(sum(r['turn_right'] for r in rows), n)}")
    for k, f in (("split", lambda r: r["item"]["split"]), ("src", lambda r: r["item"]["src"]), ("lang", lambda r: r["item"]["lang"])):
        for v in sorted({f(r) for r in rows}):
            s = [r for r in rows if f(r) == v]
            print(f"  {k} {v}: first call right {pct(sum(r['first_right'] for r in s), len(s))}, fully right {pct(sum(r['outcome'] == 'ok' for r in s), len(s))}")
    ax = [r for r in rows if r["args_exact"] is not None]
    print(f"exact args {pct(sum(r['args_exact'] for r in ax), len(ax))}; declined y/N {sum(r['declined'] > 0 for r in rows)} prompts, "
          f"wrong y/N handling {sum(r['yn_wrong'] for r in rows)}; earlier turns as scripted {sum(r['ctx_as_scripted'] for r in rows)}/"
          f"{sum(len(r['item']['ctx']) for r in rows)}")
    print("\n| class | n | first call right [95% CI] | " + " | ".join(OUTCOMES[1:]) + " | exact args |")
    print("|---|---:|---|" + "---:|" * (len(OUTCOMES) - 1) + "---|")
    for c in sorted(by):
        rs = by[c]
        a = [r for r in rs if r["args_exact"] is not None]
        print(f"| {c} | {len(rs)} | {pct(sum(r['first_right'] for r in rs), len(rs))} | " +
              " | ".join(str(sum(r["outcome"] == o for r in rs)) for o in OUTCOMES[1:]) + f" | {sum(r['args_exact'] for r in a)}/{len(a)} |")
    fails = [r for r in rows if r["outcome"] != "ok"]
    print(f"\nfailures {len(fails)}:")
    for r in sorted(fails, key=lambda r: (r["outcome"], r["item"]["cls"])):
        print(f"  {r['outcome']:12} {r['item']['cls']:15} {r['item']['text']!r} -> {r['calls'][:3]} {json.dumps(r['first_args'], ensure_ascii=False)[:100]}")
    json.dump({"prompts": n, "results": rows}, open(path, "w"), indent=1, ensure_ascii=False)


def main():
    a = sys.argv[1:]
    if a[0] == "fixtures":
        for p, c in EVAL_FIX.items():
            f = a[1] + p
            if c is None:
                continue  # an empty folder: run-eval.sh makes it with mmd (mcopy skips empty folders)
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "w").write(c)
    elif a[0] == "count":
        rs = items([a[1]], fast=len(a) > 2 and ("hand" if a[2] == "hand" else a[2] == "1"))
        c = {}
        for r in rs:
            c[r["cls"]] = c.get(r["cls"], 0) + 1
        print(len(rs), sum(len(r["ctx"]) + 1 for r in rs), "turns", json.dumps(c))
    elif a[0] in ("report", "rescore"):
        report(a[1], a[2:], a[0] == "rescore")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
