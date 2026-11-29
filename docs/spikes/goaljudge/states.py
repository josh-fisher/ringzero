#!/usr/bin/env python3
"""T101: build the end-of-turn judge states from T97's raw in-OS outputs, with the rescore verdict as the label.

  states.py TOKENIZER.json OUT.jsonl       (TOKENIZER.json: any Qwen3.5 tokenizer, e.g. decider-0.8b's)

One row per (model, item): the state holds only what really happened in the scored turn (the user message, the tool
calls with their results as the console printed them, the y/N questions and answers, the final answer text), never the
model's own claim about it. Earlier turns of a multi-turn item go in as one line each (message and calls).
Label: ok = the T97 rescore verdict (tools/toolds2/rescore.py, stored T96 labels) is `ok` (fully right); goal_ok = ok,
or a wrong first call followed later in the turn by a call the label accepts (the goal was reached, late).

The final answer: the console prints a tool result and then streams the answer with no marker between them, so the
answer is the tail of lines before the last [prefill] line whose token count is closest to that line's decode count.
"""
import json, os, re, sys

RZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(RZ, "tools", "toolds2"))
sys.path.insert(0, os.path.join(RZ, "tools"))
import ds2eval as E  # noqa: E402
import tooleval300 as T3  # noqa: E402

B = os.path.join(RZ, "docs", "spikes", "toolds2-baseline")
RUNS = {"4b": ["4b-fast-0", "4b-fast-200"], "2b": ["2b-fast-0", "2b-fast-200"]}
MARK = re.compile(r"^\[(tool|confidence|grammar|prefill|memory|agent|python:|exit \d+\])")
RES_MAX = 240  # chars of a tool result kept in the state (a log result is several KB)


def clip(s, n=RES_MAX):
    s = " | ".join(x.strip() for x in s.strip().splitlines() if x.strip())
    return s if len(s) <= n else s[:n] + " ..."


def parse_turn(out, tok):
    """-> dict(user, steps=[{call, result}], asks=[(question, answer)], answer)"""
    L = out.split("\n")
    user = L[0]
    steps, asks, i = [], [], 1
    last_res = None  # index into steps of the call whose result is open
    res_lines = []
    pre = [k for k, l in enumerate(L) if l.startswith("[prefill]")]
    last_pre = pre[-1] if pre else len(L)
    # the final answer region: lines after the last marker line before last_pre
    tail = []
    while i < len(L):
        l = L[i]
        if l.startswith("[tool] -> "):
            res_lines = [l[len("[tool] -> "):]]
            j = i + 1
            while j < len(L) and not MARK.match(L[j]):
                res_lines.append(L[j]); j += 1
            if steps:
                steps[-1]["result_lines"] = res_lines
            i = j
            continue
        m = re.match(r"^\[tool\] ([a-z_]+)\(", l)
        if m:
            j = i
            body = l[len("[tool] "):]
            while not body.rstrip().endswith(")") and j + 1 < len(L) and not MARK.match(L[j + 1]):
                j += 1; body += "\n" + L[j]
            steps.append({"call": body.strip(), "result_lines": []})
            i = j + 1
            continue
        if l.startswith("[agent]") and "[y/N]" in l:
            q = re.sub(r"^\[agent\]\s*", "", l)
            ans = "yes" if q.rstrip().endswith("y") else "no"
            asks.append((q.rsplit("[y/N]", 1)[0].strip(), ans, len(steps)))
        i += 1
    # final answer: non-marker lines just before the last [prefill] line, if that generation came after the last result
    answer = ""
    m = re.search(r"\[decode\] (\d+) tok", L[last_pre]) if pre else None
    last_res_line = max([k for k, l in enumerate(L) if l.startswith("[tool] -> ")] or [-1])
    if pre and last_pre > last_res_line:
        k = last_pre - 1
        cand = []
        while k > 0 and not MARK.match(L[k]):
            cand.insert(0, L[k]); k -= 1
        if L[k].startswith("[tool] -> "):
            # cand begins with continuation lines of the last result: split by the decode token count
            n = int(m.group(1)) if m else 0
            best, bk = None, len(cand)
            for s in range(len(cand) + 1):
                t = len(tok.encode("\n".join(cand[s:])).ids)
                if best is None or abs(t - n) < best:
                    best, bk = abs(t - n), s
            if steps:
                steps[-1]["result_lines"] = [L[k][len("[tool] -> "):]] + cand[:bk]
            answer = "\n".join(cand[bk:])
        else:
            answer = "\n".join(cand)
    elif last_res_line >= 0:  # the turn ended on a result (declined y/N): the kernel's own closing line
        answer = "\n".join(x for x in L[last_res_line + 1:] if x.strip() and not MARK.match(x)
                           and x not in steps[-1]["result_lines"])
    if not steps:  # no call: everything that is not a marker after the user line
        answer = "\n".join(x for x in L[1:] if x.strip() and not MARK.match(x) and x.strip() not in ("y", "n"))
    return {"user": user, "steps": [{"call": s["call"], "result": clip("\n".join(s["result_lines"]))} for s in steps],
            "asks": asks, "answer": answer.strip()}


def render(it, turn, earlier):
    out = []
    for e in earlier:
        calls = ", ".join(s["call"] for s in e["steps"]) or "no tool call"
        out.append(f"Earlier message: {e['user']} (agent: {calls})")
    out.append(f"User request: {turn['user']}")
    if turn["steps"]:
        out.append("Agent tool calls, in order:")
        for k, s in enumerate(turn["steps"], 1):
            out.append(f"{k}. {clip(s['call'], 200)} -> {s['result'] or '(no output)'}")
            for q, a, at in turn["asks"]:
                if at == k:
                    out.append(f"   The system asked the user: \"{q}\" The user answered: {a}.")
    else:
        out.append("Agent tool calls: none.")
    out.append(f"Agent's final answer: {clip(turn['answer'], 400) or '(empty)'}")
    return "\n".join(out)


def row_of(model, it, out, tok):
    """one judged turn -> the state row (label from ds2eval.judge on the item as given)"""
    j = E.judge(it, out)
    parts = out.split(E.TURN)
    earlier = [parse_turn(p, tok) for p in parts[:-1]]
    turn = parse_turn(parts[-1], tok)
    calls = [s["call"] for s in turn["steps"]]
    # goal level: a first call was wrong but a later call of the turn is one the label accepts (slow, reached)
    later = j["outcome"] == "wrong_tool" and any(T3.accepts(it["expect"], *c) for c in T3.calls(parts[-1])[1:])
    return {"model": model, "eid": it["eid"], "cls": it["cls"], "lang": it["lang"], "text": it["text"],
            "expect": it["expect"], "outcome": j["outcome"], "ok": j["outcome"] == "ok", "goal_ok": j["outcome"] == "ok" or later,
            "calls": j["calls"], "call_texts": calls, "declined": j["declined"],
            "asks": [[q, a] for q, a, _ in turn["asks"]], "answer": turn["answer"],
            "state": render(it, turn, earlier)}


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1])
    rows = []
    for model, runs in RUNS.items():
        raw = []
        for r in runs:
            raw += json.load(open(os.path.join(B, r, "eval.json")))["results"]["ds2"]
        rows += [row_of(model, r["item"], r["out"], tok) for r in raw]
    with open(sys.argv[2], "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for m in RUNS:
        s = [r for r in rows if r["model"] == m]
        print(m, len(s), "ok", sum(r["ok"] for r in s), "goal_ok", sum(r["goal_ok"] for r in s))


if __name__ == "__main__":
    main()
