#!/usr/bin/env python3
"""T99: an offline proxy of the in-OS EVAL v2 run, on the HF weights (GPU host), to compare a fine-tune with its base.

  hfeval.py prompts OUT.jsonl                     (Mac) dev fast + dev hand items in the exact in-OS text: boot prefix,
                                                  the eval persona in the memory slot, the SCRIPTED earlier turns
  hfeval.py run --model-dir HF IN.jsonl OUT.jsonl  (GPU) greedy, up to </tool_call> or <|im_end|>, 200 tokens max
  hfeval.py score OUT.jsonl [OUT2.jsonl]          (Mac) first call right per set and class, tooleval300 rules

Differences from the OS: no grammar constraint, no confidence ask, earlier turns as scripted (the OS replays them
live), bf16 instead of q8, and only the first assistant output is scored (no later calls, no y/N). So it measures the
first decision only; the in-OS run is the real number."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
sys.path.insert(0, os.path.join(HERE, ".."))


def prompts(out):
    import fmt, ds2eval as E
    from world import EVAL_PERSONA
    d = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", "eval_dev.jsonl")
    its = [(i, "fast") for i in E.items([d], fast=True)] + [(i, "hand") for i in E.items([d], fast="hand")]
    with open(out, "w") as f:
        for it, s in its:
            turns = [dict(t) for t in it["ctx"]] + [{"user": it["text"], "steps": [], "answer": None}]
            seg = fmt.render({"slot": it.get("slot") or [f"{k}: {v}" for k, v in EVAL_PERSONA], "turns": turns})
            f.write(json.dumps({"eid": it["eid"], "set": s, "prompt": "".join(t for t, _ in seg)}, ensure_ascii=False) + "\n")
    print(f"{len(its)} prompts")


def run(model_dir, inp, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    stop = [tok.convert_tokens_to_ids(t) for t in ("</tool_call>", "<|im_end|>")]
    done = {json.loads(l)["eid"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for l in open(inp):
            r = json.loads(l)
            if r["eid"] in done:
                continue
            ids = torch.tensor([tok(r["prompt"], add_special_tokens=False)["input_ids"]], device="cuda")
            with torch.no_grad():
                g = m.generate(ids, max_new_tokens=200, do_sample=False, eos_token_id=stop, pad_token_id=stop[1])
            f.write(json.dumps({"eid": r["eid"], "set": r["set"], "gen": tok.decode(g[0, ids.shape[1]:])}, ensure_ascii=False) + "\n")
            f.flush()


def first_call(gen):
    m = re.search(r"<tool_call>\s*<function=([a-z_]+)>(.*?)(?:</function>|$)", gen, re.S)
    if not m:
        return None, {}
    args = dict((k, v.strip("\n")) for k, v in re.findall(r"<parameter=([a-z_]+)>\n?(.*?)\n?</parameter>", m.group(2), re.S))
    return m.group(1), args


def score(paths):
    import ds2eval as E
    import tooleval300 as T3
    import validate as V
    d = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", "eval_dev.jsonl")
    cur = {i["eid"]: i for i in E.items([d])}
    res = {}
    for p in paths:
        rows = [json.loads(l) for l in open(p)]
        by = {}
        for r in rows:
            it = cur[r["eid"]]
            name, args = first_call(r["gen"])
            alts = [a for a in it["expect"].split("|") if a]
            if name is None:
                ok = not alts or "-" in alts
            else:
                ok = bool(alts) and T3.accepts(it["expect"], name, args) and V.rules_ok(it["args"], args)
            by.setdefault(r["set"], {}).setdefault(it["cls"], []).append(ok)
        res[p] = by
        for s, cl in sorted(by.items()):
            n = sum(len(v) for v in cl.values()); k = sum(sum(v) for v in cl.values())
            print(f"{os.path.basename(p)} {s}: first call right (args rules included) {T3.pct(k, n)}")
    if len(paths) == 2:
        a, b = res[paths[0]], res[paths[1]]
        print("\n| set | class | n | A | B |\n|---|---|---:|---:|---:|")
        for s in sorted(a):
            for c in sorted(a[s]):
                print(f"| {s} | {c} | {len(a[s][c])} | {sum(a[s][c])} | {sum(b.get(s, {}).get(c, []))} |")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prompts":
        prompts(a[1])
    elif a[0] == "run":
        run(a[a.index("--model-dir") + 1], a[-2], a[-1])
    elif a[0] == "score":
        score(a[1:])
