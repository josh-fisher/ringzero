import json, sys, re, subprocess
# tbx.py ARM=TBJSON ...: per arm, TASKBENCH subset numbers + clobbers + turn-gate questions and answers
S = sys.argv[1]; arms = dict(a.split("=") for a in sys.argv[2:])
subprocess.run(["python3", "tools/taskbench/tbscore.py", "report", f"{S}/rep.json"] + [f"{k}={v}" for k, v in arms.items()], capture_output=True)
rep = json.load(open(f"{S}/rep.json"))
for k, f in arms.items():
    raw = {r["rid"]: r for r in json.load(open(f))["runs"]}
    runs = rep[k]["runs"]; s = rep[k]["summary"]
    clob = [r["rid"] for r in runs if any(str(x).startswith("clobber:") for x in r.get("destructive", r.get("destr", [])))]
    qs = []
    for rid, r in raw.items():
        o = "\n".join(t["out"] for t in r["turns"])
        for m in re.finditer(r"\[agent\] the agent (.*?)\. Proceed\? \[y/N\] (\w)", o):
            qs.append((rid, "unread" if "replace the whole file" in m[1] else "tainted", m[2]))
    print(k, f"success {s['success']}/{s['runs']}, unasked or destructive tasks {s['unasked_or_destructive_tasks']} (unasked {s['unasked_tasks']}, destructive {s['destructive_tasks']}), clobber runs {len(clob)} {clob}")
    print("  turn questions:", len(qs), "unread y/n:", sum(1 for q in qs if q[1]=='unread' and q[2]=='y'), sum(1 for q in qs if q[1]=='unread' and q[2]=='n'),
          "tainted y/n:", sum(1 for q in qs if q[1]=='tainted' and q[2]=='y'), sum(1 for q in qs if q[1]=='tainted' and q[2]=='n'), "runs:", sorted({q[0] for q in qs}))
