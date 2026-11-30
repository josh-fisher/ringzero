#!/usr/bin/env python3
"""T114: classify the turns the judge flagged but the retry did not fix (T109 judge-on runs).

  classify.py MODEL OFF_DIR,OFF_DIR2 ON_DIR,ON_DIR2 [-v]

Classes (label of the item, the calls of the judge-on turn):
  ask        the item needs a question to the user (cls ask_user: the request lacks the target or the value)
  no_tool    the item needs an answer without a tool (expect empty, not ask_user): a call ran instead
  wrong_tool the first call is the wrong tool
  arg_repeat the right tool with a wrong argument, and after the hint the same call came back or no new call ran
  other      the rest (sequence, wrong argument changed but still wrong, y/N)"""
import re, sys
sys.argv, _a = sys.argv[:1], sys.argv[1:]
import analyze as A  # noqa: E402

CALL = re.compile(r"^\[tool\] ([a-z_]+\(.*\))$", re.M)


def cls(r, J):
    it, out = r["item"], A.last_turn(r["out"])
    if not it["expect"]:
        return "ask" if it["cls"] == "ask_user" else "no_tool"
    if r["outcome"] == "wrong_tool":
        return "wrong_tool"
    if r["outcome"] == "bad_args":
        h = out.find("[judge] not done yet")
        before, after = CALL.findall(out[:h]), CALL.findall(out[h:])
        if not after or J["repeat"] or any(c in before for c in after):
            return "arg_repeat"
    return "other"


PROGRAMS = ["jq", "sort", "rg", "sqlite3", "lua", "qjs", "wc", "uniq"]
WHY = {"not run yet": 1, "wrong tool": 2, "looping": 3, "only asked or answered": 4}


def hint(r, J):
    """The T114 hint kind of kernel/src/agent.rs judge_hint on this trace (ask / program / T109 choice name)."""
    out = A.last_turn(r["out"]); h = out.find("[judge] P(")
    steps = CALL.findall(out[:h])
    earlier = [t.get("text", "") for t in r["item"]["ctx"]] + CALL.findall("\n".join(r["out"].split(A.E.TURN)[:-1]))
    ctx = "\n".join([r["item"]["text"]] + earlier)
    if not any(w.lstrip("\"'").startswith("/") for w in ctx.split()):
        for c in steps:
            m = re.search(r"path=(/(?:home|notes)/[^,)]*)", c)
            if m and m.group(1) not in ctx:
                return "ask"
            m = re.match(r"remember\(.*value=(.*)\)$", c)
            if m and m.group(1) and m.group(1).lower() not in ctx.lower():
                return "ask"
    why = WHY[J["why"]]
    if why == 4:
        return "ask"
    words = re.split(r"[^a-z0-9]", r["item"]["text"].lower())
    for p in PROGRAMS:
        if p in words and why in (1, 2) and not any(c.startswith(f"run_wasm(path={p}") for c in steps):
            return "program"
    return J["why"]


def main():
    model, off_d, on_d = _a[:3]
    off, on = A.load(off_d), A.load(on_d)
    c = {}
    for i in sorted(set(off) & set(on)):
        J = A.judge_info(on[i]["out"])
        if not J or not J["no"] or off[i]["outcome"] == "ok" or on[i]["outcome"] == "ok":
            continue
        k = cls(on[i], J)
        c.setdefault(k, []).append(i)
        if "-v" in _a:
            print(f"  {k:10} {hint(on[i], J):11} {i} {on[i]['item']['cls']:14} {on[i]['outcome']:10} {J['why']:12} {on[i]['item']['text'][:70]}")
    hs = {}
    for i in sorted(set(off) & set(on)):
        J = A.judge_info(on[i]["out"])
        if J and J["no"]:
            k = "falseno" if off[i]["outcome"] == "ok" else "caught"
            hs.setdefault(k, {}).setdefault(hint(on[i], J), 0)
            hs[k][hint(on[i], J)] += 1
    print(f"  T114 hint on the T109 hinted turns: {hs}")
    n = sum(len(v) for v in c.values())
    print(f"{model}: {n} flagged, not fixed: " + ", ".join(f"{k} {len(c.get(k, []))}" for k in ("ask", "no_tool", "wrong_tool", "arg_repeat", "other")))


if __name__ == "__main__":
    main()
