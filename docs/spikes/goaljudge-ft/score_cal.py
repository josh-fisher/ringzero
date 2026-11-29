#!/usr/bin/env python3
"""T105 (GPU host only): reload the merged T103 model from disk and score states with the c2 question.

  score_cal.py MODEL_DIR OUT.json TAG=STATES.jsonl [TAG=STATES.jsonl ...]

MODEL_DIR is train.py's OUT/model (merged LoRA, a Decider-loadable folder). Items, temperature and P(goal reached)
are train.py's (imported, not copied). OUT.json maps TAG -> {model:eid -> {c2, c2_probs}}; an existing OUT.json is
updated, so a later states file (the T98 2B turns) can be added in a second run.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402


def main():
    md, outp = sys.argv[1:3]
    T.torch.cuda.set_per_process_memory_fraction(0.6)  # the GPU host serves live services
    model = T.DecisionModel(md, grad_ckpt=False).cuda()
    names = T.render_question(T.C2)["names"]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for spec in sys.argv[3:]:
        tag, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path)]
        pr = T.score(model, [T.item(model.tok, r["state"], T.C2)[0] for r in rows])
        res[tag] = {f"{r['model']}:{r['eid']}": {"c2": T.p_good(p, names), "c2_probs": dict(zip(names, p))}
                    for r, p in zip(rows, pr)}
        print(tag, len(rows), "scored", flush=True)
    json.dump(res, open(outp, "w"))
    print("peak VRAM", f"{T.torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
