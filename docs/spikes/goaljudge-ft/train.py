#!/usr/bin/env python3
"""T103 (GPU host only): LoRA fine-tune of Mapika/decider-0.8b on the T102 choice question c2, then scoring.

  train.py DATA_DIR STATES2.jsonl SANITY.jsonl OUT_DIR [--epochs 3] [--lr 2e-4] [--rank 16]

DATA_DIR holds build_data.py's train.jsonl / val.jsonl. STATES2.jsonl is T102's file (the 760 T97 states without the
final answer); every row is scored, the analysis uses only the odd eids (the test half). SANITY.jsonl is the decider
repo's teacher_data/custom_questions.jsonl (non-ringzero decider questions with teacher answers).
Items are built exactly as Decider.system_one builds them (state-first layout, options in the given order); the
answer is the softmax of the letter logits at temperature 1.03 (decider_config.json). Epoch 0 = the stock model.
The checkpoint is picked on the validation split (AUROC of P(done) + P(only asked or answered) for failed vs right
turns), never on the T97 states. Writes OUT_DIR/scores.json, OUT_DIR/log.jsonl, OUT_DIR/sanity.json and the merged
best model in OUT_DIR/model (weights stay on the GPU host).
"""
import json, math, os, random, shutil, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import snapshot_download

SNAP = snapshot_download("Mapika/decider-0.8b")
sys.path.insert(0, SNAP)
from decider.model import DecisionModel, collate  # noqa: E402
from decider.prompt import build, MAX_OPTIONS  # noqa: E402
from decider.infer import Q, Example  # noqa: E402
from decider.systemone import render_question, render_state  # noqa: E402

C2 = {"type": "choice", "instructions": "Look only at the tool calls that ran. What is the state of the user's request?",
      "criteria": {"done": "the action the user asked for ran, or the user answered no to its confirmation",
                   "not run yet": "the asked action has not run: the calls only looked around (list, read, search) "
                                  "or there were no calls",
                   "wrong tool": "a call ran, but it is the wrong tool or the wrong target for what the user asked",
                   "looping": "the same or similar calls repeat without progress",
                   "only asked or answered": "the user only asked a question that needs no tool, or the request did "
                                             "not say enough to act on, so no action was needed"}}  # = judge2.C2
GOOD = ("done", "only asked or answered")
TEMP = 1.03
MAX_CTX = 2048


class Keep:
    def shuffle(self, x): pass
    def sample(self, xs, k): return xs[:k]


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(x.dtype)

    def merged(self):
        return (self.base.weight.float() + self.scale * self.B @ self.A).to(self.base.weight.dtype)


def add_lora(model, r, alpha):
    loras = {}
    for name, mod in list(model.lm.model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and ".layers." in f".{name}.":
                lo = LoRA(ch, r, alpha).to(ch.weight.device); setattr(mod, cn, lo); loras[f"{name}.{cn}"] = lo
    return loras


def item(tok, state, qspec, gold=0):
    rq = render_question(qspec)
    it = build(Example(render_state(state), [Q(rq["question"], list(rq["options"]), gold)]), tok, Keep(), max_options=MAX_OPTIONS,
               max_ctx_tokens=MAX_CTX, layout="state_first")
    return it, rq


@torch.no_grad()
def score(model, items, per_tok=16384):
    model.eval()
    res = [None] * len(items)
    for idx in token_batches(items, sorted(range(len(items)), key=lambda i: len(items[i]["ids"])), per_tok):
        bt = collate([items[j] for j in idx], model.tok.pad_token_id)
        lg = model.slot_logits(*[bt[k].cuda() for k in ("input_ids", "attention_mask", "slot_idx", "slot_batch", "nopts")])
        pr = torch.softmax(lg / TEMP, -1).cpu()
        for c, j in enumerate(idx):
            res[j] = pr[c, :items[j]["nopts"][0]].tolist()
    model.train()
    return res


def token_batches(items, order, max_tok):
    """consecutive runs of `order` whose padded size (longest x count) stays within max_tok"""
    out, cur, mx = [], [], 0
    for i in order:
        n = len(items[i]["ids"])
        if cur and max(mx, n) * (len(cur) + 1) > max_tok:
            out.append(cur); cur, mx = [], 0
        cur.append(i); mx = max(mx, n)
    return out + ([cur] if cur else [])


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def p_good(pr, names):
    return sum(p for p, n in zip(pr, names) if n in GOOD)


def main():
    a = sys.argv[1:]
    data, st2, sanity, od = a[:4]
    opt = {k: float(a[a.index(k) + 1]) for k in ("--epochs", "--lr", "--rank") if k in a}
    epochs, lr, rank = int(opt.get("--epochs", 3)), opt.get("--lr", 2e-4), int(opt.get("--rank", 16))
    os.makedirs(od, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.6)  # the GPU host serves live services: stay near 10 GB
    torch.manual_seed(103); rng = random.Random(103)
    logf = open(os.path.join(od, "log.jsonl"), "a")
    def log(**k):
        print(json.dumps(k), flush=True); logf.write(json.dumps(k) + "\n"); logf.flush()

    model = DecisionModel(SNAP).cuda(); tok = model.tok
    names = render_question(C2)["names"]
    train = [json.loads(l) for l in open(os.path.join(data, "train.jsonl"))]
    val = [json.loads(l) for l in open(os.path.join(data, "val.jsonl"))]
    test = [json.loads(l) for l in open(st2)]
    tr_items = [item(tok, r["state"], C2, names.index(r["label"]))[0] for r in train]
    va_items = [item(tok, r["state"], C2)[0] for r in val]
    te_items = [item(tok, r["state"], C2)[0] for r in test]
    va_good = [r["label"] in GOOD for r in val]
    # sanity: the first 20 non-ringzero questions (noul or choice) of the decider's teacher data
    san = []
    for l in open(sanity):
        e = json.loads(l)
        for q in e["questions"]:
            if len(san) < 20 and q.get("type") in ("noul", "choice") and "answer" in q:
                spec = {k: q[k] for k in ("type", "instructions", "criteria") if k in q}
                it, rq = item(tok, e["state"], spec)
                gold = rq["names"].index(q["answer"]) if q["answer"] in rq["names"] else None
                if gold is not None:
                    san.append((it, gold))
    log(event="data", train=len(tr_items), val=len(va_items), test=len(te_items), sanity=len(san),
        train_tok=sum(len(i["ids"]) for i in tr_items))

    def evaluate(ep):
        pv = score(model, va_items)
        g = [p_good(p, names) for p in pv]
        auc = auroc([1 - x for x, y in zip(g, va_good) if not y], [1 - x for x, y in zip(g, va_good) if y])
        acc = sum(max(range(len(p)), key=p.__getitem__) == names.index(r["label"]) for p, r in zip(pv, val)) / len(val)
        pt = score(model, te_items)
        ps = score(model, [s[0] for s in san])
        sacc = sum(max(range(len(p)), key=p.__getitem__) == s[1] for p, s in zip(ps, san)) / max(1, len(san))
        log(event="eval", epoch=ep, val_auroc=round(auc, 4), val_acc=round(acc, 4), sanity_acc=round(sacc, 3),
            peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        return auc, pv, pt, ps

    res = {}
    auc0, pv, pt, ps0 = evaluate(0)
    res[0] = (pv, pt, ps0)
    for p in model.parameters():
        p.requires_grad_(False)
    loras = add_lora(model, rank, 2 * rank)
    model.lm.enable_input_require_grads()
    params = [p for lo in loras.values() for p in (lo.A, lo.B)]
    log(event="lora", modules=len(loras), params=sum(p.numel() for p in params), rank=rank, lr=lr, epochs=epochs)
    o = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    # batches by tokens, about 8k tokens each
    batches = token_batches(tr_items, sorted(range(len(tr_items)), key=lambda i: len(tr_items[i]["ids"])), 8192)
    total, step = epochs * len(batches), 0
    best = (auc0, 0, None)
    t0 = time.time()
    model.train()
    for ep in range(1, epochs + 1):
        rng.shuffle(batches); ce_acc = []
        for b in batches:
            lr_now = lr * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / total))
            for g in o.param_groups:
                g["lr"] = lr_now
            bt = collate([tr_items[i] for i in b], tok.pad_token_id)
            bt = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in bt.items()}
            loss = F.cross_entropy(model(bt), bt["golds"])
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); o.step(); o.zero_grad(set_to_none=True)
            ce_acc.append(loss.item()); step += 1
            if step % 50 == 0:
                log(event="train", step=step, total=total, ce=round(sum(ce_acc[-50:]) / len(ce_acc[-50:]), 4),
                    min=round((time.time() - t0) / 60, 1))
        auc, pv, pt, ps = evaluate(ep)
        res[ep] = (pv, pt, ps)
        if auc > best[0]:
            best = (auc, ep, {k: (lo.A.detach().clone(), lo.B.detach().clone()) for k, lo in loras.items()})
    log(event="pick", epoch=best[1], val_auroc=round(best[0], 4), train_min=round((time.time() - t0) / 60, 1))
    ep = best[1]
    pv, pt, ps = res[ep]
    out = {"picked_epoch": ep, "names": names, "epochs": {}}
    for e, (v, t, s) in res.items():
        out["epochs"][e] = {"val": v, "test": {f"{r['model']}:{r['eid']}": {"c2": p_good(p, names), "c2_probs": dict(zip(names, p))}
                                               for r, p in zip(test, t)},
                            "sanity": [{"probs": p, "gold": g} for p, (_, g) in zip(s, san)]}
    json.dump(out, open(os.path.join(od, "scores.json"), "w"))
    if best[2] is not None:  # merge the picked LoRA into the base weights and save a Decider-loadable folder
        for k, lo in loras.items():
            lo.A.data, lo.B.data = best[2][k]
        for name, mod in list(model.lm.model.named_modules()):
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, LoRA):
                    ch.base.weight.data = ch.merged(); setattr(mod, cn, ch.base)
        model.lm.save_pretrained(os.path.join(od, "model")); tok.save_pretrained(os.path.join(od, "model"))
        for f in ("decider_config.json", "chat_template.jinja", "generation_config.json"):
            if os.path.exists(os.path.join(SNAP, f)):
                shutil.copy(os.path.join(SNAP, f), os.path.join(od, "model", f))
        shutil.copytree(os.path.join(SNAP, "decider"), os.path.join(od, "model", "decider"), dirs_exist_ok=True)
        log(event="saved", path=os.path.join(od, "model"))
    log(event="done", peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))


if __name__ == "__main__":
    main()
