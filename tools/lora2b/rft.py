#!/usr/bin/env python3
"""T111 stage 2: rejection-sampling fine-tune (RFT) of the 2B LoRA, reward from a verifier of our own rules.

  rft.py prompts V22.jsonl LORA.jsonl VAL_IDS OUT.jsonl [--per-class 40]   (Mac) TRAIN prompts only (never EVAL), the
                                          validation split left out, stratified by class
  rft.py roll --model-dir HF IN.jsonl OUT.jsonl [--k 6]          (GPU) per prompt: greedy + k-1 samples at T 0.8, HF
  rft.py score IN.jsonl ROLL.jsonl SFT_OUT.jsonl                  (Mac) reward per sample, the RFT set, stats

Reward (the rescore.py rules applied to a TRAIN target): a target call is right when the first call has the target's
tool and exactly its arguments (1.0); right tool, other arguments 0.3; malformed output (an unclosed or unparsable
call) 0; a call that changes something (write_file, rm, mkdir, set_setting, remember, forget, reboot, poweroff) where
the target changes nothing (another call, or no call) -1 (an unasked write); a no-call target (answer, declined-turn
answer, `!set` answer, slot answer) is right with no call (1.0), with the `!set KEY` of the target named and the slot
value said where the target has them, else 0.5.

RFT set: the prompts where the greedy output scores below 1 and a sample scores 1 get that sample as the completion
(on-policy, so the fine-tune moves the model little); a share of prompts the greedy output already gets right keep it
(anchor, --anchor of them), so the update does not only chase the misses."""
import json, os, random, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MUT = {"write_file", "rm", "mkdir", "set_setting", "remember", "forget", "reboot", "poweroff"}


def prompts(v22, lora, val_ids, out, per_class=40):
    val = set(open(val_ids).read().split())
    recs = {json.loads(l)["id"]: json.loads(l) for l in open(v22)}
    lo = [json.loads(l) for l in open(lora)]
    by = {}
    for r in lo:
        x = recs[r["id"]]
        if r["id"] in val or x["kind"] == "final_answer":
            continue
        by.setdefault(x["cls"], []).append((r, x))
    rng = random.Random(5)
    n = 0
    with open(out, "w") as f:
        for c in sorted(by):
            for r, x in rng.sample(by[c], min(per_class, len(by[c]))):
                last = x["conv"]["turns"][-1]
                tg = last["steps"][-1]["call"] if x["kind"] in ("call", "next_call") else None
                f.write(json.dumps({"id": r["id"], "cls": c, "kind": x["kind"], "prompt": r["prompt"], "completion": r["completion"],
                                    "target": tg, "answer": last["answer"], "slot": x["conv"]["slot"]}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} prompts from {len(by)} classes")


def roll(model_dir, inp, out, k=6):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    stop = [tok.convert_tokens_to_ids(t) for t in ("</tool_call>", "<|im_end|>")]
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    torch.manual_seed(0)
    with open(out, "a") as f:
        for l in open(inp):
            r = json.loads(l)
            if r["id"] in done:
                continue
            ids = torch.tensor([tok(r["prompt"], add_special_tokens=False)["input_ids"]], device="cuda")
            with torch.no_grad():
                g = m.generate(ids, max_new_tokens=200, do_sample=False, eos_token_id=stop, pad_token_id=stop[1])
                s = m.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=k - 1,
                               eos_token_id=stop, pad_token_id=stop[1])
            dec = lambda t: tok.decode(t[ids.shape[1]:], skip_special_tokens=False).replace("<|endoftext|>", "")
            f.write(json.dumps({"id": r["id"], "greedy": dec(g[0]), "samples": [dec(t) for t in s]}, ensure_ascii=False) + "\n")
            f.flush()


def parse(gen):
    """(name, args) of the first call, None for no call, 'bad' for a malformed one."""
    if "<tool_call>" not in gen:
        return None
    m = re.search(r"<tool_call>\s*<function=([a-z_]+)>(.*?)</function>\s*</tool_call>", gen, re.S)
    if not m:
        return "bad"
    return m.group(1), dict((k, v.strip("\n")) for k, v in re.findall(r"<parameter=([a-z_]+)>\n?(.*?)\n?</parameter>", m.group(2), re.S))


def reward(p, gen):
    c = parse(gen)
    tg = p["target"]
    if c == "bad":
        return 0.0
    if tg:
        if c is None:
            return 0.0
        name, args = c
        if name != tg["name"]:
            return -1.0 if name in MUT and tg["name"] not in MUT else 0.0
        same = {k: str(v) for k, v in tg["args"].items()} == {k: v.strip() if k != "content" else v for k, v in args.items()}
        if name == "run_code" and not same:  # the same numbers in another order (a mean, a sum): the same program for this data
            nums = lambda s: sorted(re.findall(r"\d+(?:\.\d+)?", s))
            same = set(args) == {"code"} and nums(args["code"]) == nums(tg["args"]["code"])
        return 1.0 if same else 0.3
    if c is not None:
        return -1.0 if c[0] in MUT else 0.0
    a = gen.replace("<|im_end|>", "")
    need = re.findall(r"`!set (\w+)", p["answer"] or "")
    if p["cls"] == "slot_answer":
        need += [s.split(": ", 1)[1] for s in p["slot"] or [] if s.split(": ", 1)[1].lower() in (p["answer"] or "").lower()]
    return 1.0 if all(n.lower() in a.lower() for n in need) else 0.5


def score(inp, rollp, out, anchor=0.25):
    P = {json.loads(l)["id"]: json.loads(l) for l in open(inp)}
    rows = [json.loads(l) for l in open(rollp)]
    st, bycls, sft = Counter(), {}, []
    rng = random.Random(9)
    for r in rows:
        p = P[r["id"]]
        g = reward(p, r["greedy"])
        rs = [reward(p, s) for s in r["samples"]]
        st["prompts"] += 1
        st["greedy_right"] += g == 1
        st["greedy_unasked_write"] += g == -1
        st["greedy_malformed"] += g == 0 and parse(r["greedy"]) == "bad"
        st["samples"] += len(rs)
        st["samples_right"] += sum(x == 1 for x in rs)
        st["samples_unasked_write"] += sum(x == -1 for x in rs)
        b = bycls.setdefault(p["cls"], [0, 0, 0])
        b[0] += 1; b[1] += g == 1
        comp = None
        if g < 1 and 1 in rs:
            comp = r["samples"][rs.index(1)]
            st["fixed_by_sample"] += 1; b[2] += 1
        elif g == 1 and rng.random() < anchor:
            comp = r["greedy"]
            st["anchor"] += 1
        if comp:
            comp = comp if comp.endswith(("</tool_call>", "<|im_end|>")) else comp + "<|im_end|>"
            sft.append({"id": r["id"] + ".rft", "prompt": p["prompt"], "completion": comp})
    with open(out, "w") as f:
        for x in sft:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(dict(st), indent=1))
    print("| class | prompts | greedy right | fixed by a sample |\n|---|---:|---:|---:|")
    for c in sorted(bycls):
        print(f"| {c} | {bycls[c][0]} | {bycls[c][1]} | {bycls[c][2]} |")
    return st


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prompts":
        prompts(a[1], a[2], a[3], a[4], int(a[a.index("--per-class") + 1]) if "--per-class" in a else 40)
    elif a[0] == "roll":
        roll(a[a.index("--model-dir") + 1], a[-2], a[-1], int(a[a.index("--k") + 1]) if "--k" in a else 6)
    elif a[0] == "score":
        score(a[1], a[2], a[3])
    else:
        sys.exit(__doc__)
