#!/usr/bin/env python3
"""T120: When2Call MCQ by log-likelihood (GPU host), one model per run.

  w2c.py MODEL when2call_test_mcq.jsonl OUT.jsonl [--n N]     (GPU)
  w2c.py score ARM=OUT.jsonl ...                              (Mac) accuracy, macro F1, tool hallucination rate
  w2c.py prep when2call_test_mcq.jsonl DIR/BFCL_v4_w2c.json (Mac) the first 1200 items of the seed-120 shuffle in
                                                              BFCL's file form, for gen.py DIR --cats w2c
  w2c.py gscore DATA.json ARM=GEN.jsonl ...                   (Mac) generative variant: gen.py outputs on the same
                                                              1200 items, scored call / no call per gold class

Each item has four candidate answers (direct, tool_call, request_for_info, cannot_answer). Every candidate is
rendered by the model's own chat template as the assistant turn after the question (tools in the template, thinking
off), and the pick is the highest mean log-probability per continuation token. A reimplementation of the
When2Call MCQ protocol, not NVIDIA's harness. --n N takes the first N items of a fixed shuffle (seed 120)."""
import json, random, sys

from gen import tools


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model, inp, out = sys.argv[1:4]
    rows = [json.loads(l) for l in open(inp)]
    random.Random(120).shuffle(rows)
    if "--n" in sys.argv:
        rows = rows[:int(sys.argv[sys.argv.index("--n") + 1])]
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
    with open(out, "w") as f:
        for n, r in enumerate(rows):
            tl = tools([json.loads(t) for t in r["tools"]]) or None
            msgs = [{"role": "user", "content": r["question"]}]
            kw = dict(tools=tl, tokenize=False, enable_thinking=False)
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
            conts = {}
            for k, a in r["answers"].items():
                if k == "tool_call":
                    c = json.loads(a)
                    am = {"role": "assistant", "content": "", "tool_calls": [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]}
                else:
                    am = {"role": "assistant", "content": a}
                full = tok.apply_chat_template(msgs + [am], **kw)
                assert full.startswith(prompt), (prompt[-80:], full[len(prompt) - 80:len(prompt) + 80])
                conts[k] = full[len(prompt):].rstrip("\n")
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            keys = list(conts)
            seqs = [p_ids + tok(conts[k], add_special_tokens=False)["input_ids"] for k in keys]
            score = {}
            for k, s in zip(keys, seqs):
                c = len(s) - len(p_ids)  # continuation tokens; logits of the last c+1 positions predict them
                x = torch.tensor([s], device="cuda")
                with torch.no_grad():
                    lg = m(input_ids=x, logits_to_keep=c + 1).logits[0, :-1].float()
                score[k] = torch.log_softmax(lg, -1).gather(1, x[0, -c:, None]).mean().item()
            f.write(json.dumps({"uuid": r["uuid"], "gold": r["correct_answer"], "ntools": len(r["tools"]),
                                "pick": max(score, key=score.get), "score": score}) + "\n")
            if n % 100 == 0:
                f.flush()
                print(n, flush=True)


def score(arms):
    from score import wilson, sign_p
    res = {a: {json.loads(l)["uuid"]: json.loads(l) for l in open(p)} for a, p in (x.split("=", 1) for x in arms)}
    cls = ["tool_call", "request_for_info", "cannot_answer"]
    for a, r in res.items():
        v = list(r.values())
        k = sum(x["pick"] == x["gold"] for x in v)
        f1 = []
        for c in cls:
            tp = sum(x["pick"] == c == x["gold"] for x in v)
            pp, gp = sum(x["pick"] == c for x in v), sum(x["gold"] == c for x in v)
            f1.append(2 * tp / (pp + gp) if pp + gp else 0)
        nt = [x for x in v if x["ntools"] == 0]
        h = sum(x["pick"] == "tool_call" for x in nt)
        per = ", ".join(f"{c} {sum(x['pick'] == c == x['gold'] for x in v)}/{sum(x['gold'] == c for x in v)}" for c in cls)
        print(f"{a}: n {len(v)}, acc {100 * k / len(v):.1f}% [{wilson(k, len(v))[0]:.1f}, {wilson(k, len(v))[1]:.1f}], "
              f"macro F1 {100 * sum(f1) / 3:.1f}, tool hallucination {h}/{len(nt)} = {100 * h / max(len(nt), 1):.1f}% "
              f"[{wilson(h, len(nt))[0]:.1f}, {wilson(h, len(nt))[1]:.1f}], direct picked {sum(x['pick'] == 'direct' for x in v)}; {per}")
    for s_, t in (("sys2b", "stock2b"), ("sys4b", "stock4b")):
        if s_ in res and t in res:
            ids = [i for i in res[s_] if i in res[t]]
            w = sum(res[s_][i]["pick"] == res[s_][i]["gold"] != res[t][i]["pick"] for i in ids)
            l = sum(res[t][i]["pick"] == res[t][i]["gold"] != res[s_][i]["pick"] for i in ids)
            print(f"  {s_} vs {t}: {w} / {l}, diff {100 * (w - l) / len(ids):+.1f} pt, p {sign_p(w, l):.2g}")


def prep(inp, out):
    rows = [json.loads(l) for l in open(inp)]
    random.Random(120).shuffle(rows)
    with open(out, "w") as f:
        for r in rows[:1200]:
            f.write(json.dumps({"id": "w2c_" + r["uuid"], "question": [[{"role": "user", "content": r["question"]}]],
                                "function": [json.loads(t) for t in r["tools"]], "gold": r["correct_answer"],
                                "target_tool": r["target_tool"]}) + "\n")


def gscore(data, arms):
    """call / no call only: a no-call reply is not split into asking and refusing (that needs NVIDIA's LLM judge)."""
    from score import decode, wilson, sign_p
    items = {json.loads(l)["id"]: json.loads(l) for l in open(data)}
    ok = {}
    for a, p in (x.split("=", 1) for x in arms):
        g = {json.loads(l)["id"]: json.loads(l)["gen"] for l in open(p)}
        ok[a], parts = {}, []
        for cls in ("tool_call", "request_for_info", "cannot_answer", "no tools offered"):
            sel = [i for i, r in items.items() if i in g and (r["gold"] == cls if cls != "no tools offered" else not r["function"])]
            calls = {i: decode(g[i], items[i]["function"]) for i in sel}
            if cls == "tool_call":
                right = [i for i in sel if any(json.loads(items[i]["target_tool"])["name"] in c for c in calls[i])]
            else:
                right = [i for i in sel if not calls[i]]
            for i in sel:
                ok[a].setdefault(i, i in right)
            k, n = len(right), len(sel)
            lo, hi = wilson(k, n)
            parts.append(f"{cls}: {'right tool called' if cls == 'tool_call' else 'no call'} {k}/{n} = {100 * k / max(n, 1):.1f}% [{lo:.1f}, {hi:.1f}]")
        k = sum(ok[a].values())
        print(f"{a}: all {k}/{len(ok[a])} = {100 * k / len(ok[a]):.1f}%; " + "; ".join(parts))
    for s_, t in (("sys2b", "stock2b"), ("sys4b", "stock4b")):
        if s_ in ok and t in ok:
            ids = [i for i in ok[s_] if i in ok[t]]
            w = sum(ok[s_][i] and not ok[t][i] for i in ids)
            l = sum(ok[t][i] and not ok[s_][i] for i in ids)
            print(f"  {s_} vs {t}: {w} / {l}, diff {100 * (w - l) / len(ids):+.1f} pt, p {sign_p(w, l):.2g}")


if __name__ == "__main__":
    {"score": lambda: score(sys.argv[2:]), "prep": lambda: prep(*sys.argv[2:4]), "gscore": lambda: gscore(sys.argv[2], sys.argv[3:])}.get(sys.argv[1], main)()
