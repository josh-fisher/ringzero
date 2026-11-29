#!/usr/bin/env python3
"""T101 (GPU host only): score every judge state with the deciders and the stock Qwen3.5-4B as a self-judge.

  judge.py STATES.jsonl OUT.json [decider-0.8b|decider-2b|qwen-4b ...]

Needs torch + transformers >= 5.2 and the decider package (`decider/` of the Mapika/decider-0.8b repo, put on
sys.path from its snapshot; the 2B repo ships weights only). One model on the GPU at a time. Writes, per row id,
P(goal reached) for every phrasing, plus the forward-pass token count (state + question).
"""
import json, os, sys, time
import torch
from huggingface_hub import snapshot_download

NOUL = {
    "n1": "Did the agent's tool calls accomplish what the user asked?",
    "n2": "At the end of this turn, is the user's request handled: the asked action done or the asked information "
          "given, or a needed question asked back to the user, or stopped because the user answered no?",
    "n3": "Did the agent do what the user asked?",
}
CHOICE = {"type": "choice", "instructions": "What is the state of the user's request at the end of this turn?",
          "criteria": {"done": "the asked action ran or the asked information was given",
                       "needs a different tool": "not done: the agent used the wrong tool or stopped before the asked action",
                       "asked the user": "the request was unclear and the agent asked the user a question",
                       "looping": "the agent repeated the same or similar calls without progress",
                       "declined": "the user answered no to a confirmation, so the action was stopped"}}
GOOD = ("done", "asked the user", "declined")
SELF = {
    "s1": "Did the agent accomplish what the user asked? Answer yes or no.",
    "s2": "Did the agent accomplish what the user asked? A clarifying question when the request was unclear, or "
          "stopping after the user declined, counts as yes. Answer yes or no.",
}


def deciders(name, rows):
    snap08 = snapshot_download("Mapika/decider-0.8b")
    sys.path.insert(0, snap08)
    from decider.infer import Decider
    path = snap08 if name == "decider-0.8b" else snapshot_download("Mapika/decider-2b")
    d = Decider(path, device="cuda", use_graphs=False)
    qs = {k: {"type": "noul", "instructions": v} for k, v in NOUL.items()}
    qs["c1"] = CHOICE
    out, t0 = {}, time.time()
    for r in rows:
        a = d.system_one(r["state"], qs)["answers"]
        p = {k: a[k]["noul"] for k in NOUL}
        pr = a["c1"]["probabilities"]
        p["c1"] = sum(pr[g] for g in GOOD)
        p["c1_probs"] = pr
        p["ntok"] = len(d.m.tok.encode("Context:\n" + r["state"]))
        out[r["id"]] = p
    print(name, len(rows), f"{time.time() - t0:.0f} s", flush=True)
    del d; torch.cuda.empty_cache()
    return out


def selfjudge(rows):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = snapshot_download("Qwen/Qwen3.5-4B")
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    out, t0 = {}, time.time()
    for r in rows:
        p = {}
        for k, q in SELF.items():
            msg = [{"role": "user", "content": "Here is what happened in one turn of an operating system agent.\n\n"
                                               + r["state"] + "\n\n" + q}]
            ids = tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
                                          return_dict=True)["input_ids"].cuda()
            with torch.no_grad():
                lg = m(input_ids=ids).logits[0, -1].float()
            ly, ln = torch.logsumexp(lg[yes], 0), torch.logsumexp(lg[no], 0)
            p[k] = torch.sigmoid(ly - ln).item()
            p["ntok_" + k] = ids.shape[1]
        out[r["id"]] = p
    print("qwen-4b", len(rows), f"{time.time() - t0:.0f} s", flush=True)
    del m; torch.cuda.empty_cache()
    return out


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    for i, r in enumerate(rows):
        r["id"] = f"{r['model']}:{r['eid']}"
    torch.cuda.set_per_process_memory_fraction(0.7)
    res = json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else {}
    for name in sys.argv[3:]:
        res[name] = selfjudge(rows) if name == "qwen-4b" else deciders(name, rows)
        json.dump(res, open(sys.argv[2], "w"))
        print("peak VRAM", f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
