#!/usr/bin/env python3
"""T102: v1 (T101, with the final answer) vs v2 (no final answer) judges, an action gate, and rule+judge combinations.

  analyze2.py STATES.jsonl SCORES.json SCORES2.json [--label ok|goal_ok] > res2_ok.txt

Builds one derived score table and hands it to analyze.py (same split, metrics, retry-loop count):
  v1-<judge>/<q>   the T101 scores (state with the final answer)
  v2-<judge>/<q>   the same judges, state without the final answer (judge2.py)
  v2g-<judge>/<q>  v2 behind an action gate: judged only when the request has an action verb (analyze.VERB) and no
                   y/N was declined; other turns count as "done" (an ask or an answer needs no tool, a decline is final)
  or-<j>, and-<j>  rule R1|R2 OR / AND the best-dev-AUROC phrasing j of each v2 and v2g judge (score = min(p, rule) /
                   p only where the rule fires), threshold fitted on dev like every judge
"""
import json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402


def main():
    a = sys.argv[1:]
    rows = [json.loads(l) for l in open(a[0])]
    lab = a[a.index("--label") + 1] if "--label" in a else "ok"
    for r in rows:
        r["id"] = f"{r['model']}:{r['eid']}"
    gate = {r["id"]: bool(A.VERB.search(r["text"])) and not r["declined"] for r in rows}
    rule = {r["id"]: A.rule_r1(r) or A.rule_r2(r) for r in rows}
    dev = [r for r in rows if int(r["eid"].split("-")[1]) % 2 == 0]
    out = {}
    for tag, path in (("v1", a[1]), ("v2", a[2])):
        for name, d in json.load(open(path)).items():
            out[f"{tag}-{name}"] = {i: {k: v for k, v in s.items() if not (k.startswith("ntok") or k.endswith("_probs"))}
                                    for i, s in d.items()}
    for name in [n for n in out if n.startswith("v2-")]:
        out["v2g-" + name[3:]] = {i: {k: (p if gate[i] else 1.0) for k, p in s.items()} for i, s in out[name].items()}
    for name in [n for n in out if n.startswith(("v2-", "v2g-"))]:
        d = out[name]
        def dev_auc(k):
            return A.auroc([1 - d[r["id"]][k] for r in dev if not r[lab]], [1 - d[r["id"]][k] for r in dev if r[lab]])
        k = max(d[next(iter(d))], key=dev_auc)
        out["or-" + name] = {i: {k: min(s[k], 0.0 if rule[i] else 1.0)} for i, s in d.items()}
        out["and-" + name] = {i: {k: s[k] if rule[i] else 1.0} for i, s in d.items()}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(out, f)
    sys.argv = ["analyze.py", a[0], f.name, "--label", lab] + (a[a.index("--json"):a.index("--json") + 2] if "--json" in a else [])
    A.main()
    os.unlink(f.name)


if __name__ == "__main__":
    main()
