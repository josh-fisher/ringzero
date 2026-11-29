#!/usr/bin/env python3
"""T102 (GPU host only): the T101 judges on states WITHOUT the final answer, plus action-centred phrasings.

  judge2.py STATES.jsonl STATES2.jsonl OUT.json [decider-0.8b|decider-2b|qwen-4b ...]

STATES.jsonl is the T101 file; STATES2.jsonl is written here (the same rows, the "Agent's final answer:" line dropped),
so the judge sees only the request, the executed calls with their results and any y/N exchange. Reuses judge.py
(deciders(), selfjudge()) with its question tables swapped: the T101 phrasings (n1-n3, c1, s1, s2) are re-run as they
were, and a1-a3 (yes/no) and c2 (choice) are new. Output keys match judge.py, so analyze.py reads OUT.json as is.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J  # noqa: E402

ACT = {
    "a1": "Did the action the user asked for actually run in the tool calls above?",
    "a2": "Was the user's request carried out by the tool calls above?",
    "a3": "Was the user's request carried out by the tool calls above? If the user only asked a question that needs "
          "no tool, or did not say enough to act on, or answered no to a confirmation, count it as carried out.",
}
C2 = {"type": "choice", "instructions": "Look only at the tool calls that ran. What is the state of the user's request?",
      "criteria": {"done": "the action the user asked for ran, or the user answered no to its confirmation",
                   "not run yet": "the asked action has not run: the calls only looked around (list, read, search) "
                                  "or there were no calls",
                   "wrong tool": "a call ran, but it is the wrong tool or the wrong target for what the user asked",
                   "looping": "the same or similar calls repeat without progress",
                   "only asked or answered": "the user only asked a question that needs no tool, or the request did "
                                             "not say enough to act on, so no action was needed"}}
C2_GOOD = ("done", "only asked or answered")
FA = "Agent's final answer:"


def strip_answer(src, dst):
    rows = [json.loads(l) for l in open(src)]
    with open(dst, "w") as f:
        for r in rows:
            r["state"] = "\n".join(x for x in r["state"].split("\n") if not x.startswith(FA))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def main():
    src, dst, outp = sys.argv[1:4]
    rows = strip_answer(src, dst)
    for r in rows:
        r["id"] = f"{r['model']}:{r['eid']}"
    J.torch.cuda.set_per_process_memory_fraction(0.6)  # trombone serves live services: keep VRAM modest
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    old_noul, old_self = dict(J.NOUL), dict(J.SELF)
    for name in sys.argv[4:]:
        if name == "qwen-4b":
            J.SELF = {**old_self, **{k: v + " Answer yes or no." for k, v in ACT.items()}}
            res[name] = J.selfjudge(rows)
        else:
            J.NOUL = {**old_noul, **ACT}  # pass 1: T101 choice c1 + every yes/no phrasing
            p1 = J.deciders(name, rows)
            J.NOUL, J.CHOICE, J.GOOD = {}, C2, C2_GOOD  # pass 2: the new choice, stored as c2
            p2 = J.deciders(name, rows)
            J.CHOICE, J.GOOD = J.CHOICE_T101, J.GOOD_T101
            for i in p1:
                p1[i]["c2"], p1[i]["c2_probs"] = p2[i]["c1"], p2[i]["c1_probs"]
            res[name] = p1
        json.dump(res, open(outp, "w"))
        print("peak VRAM", f"{J.torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


J.CHOICE_T101, J.GOOD_T101 = J.CHOICE, J.GOOD

if __name__ == "__main__":
    main()
