#!/usr/bin/env python3
"""T99 (GPU host): LoRA of Qwen3.5-2B on the toolds2 TRAIN export, loss on the completion only.

  train.py probe --model-dir HF --data lora.jsonl            checks the shared-prefix trick against a plain forward, times steps
  train.py train --model-dir HF --data lora.jsonl --out DIR  [--epochs 1 --bs 16 --lr 2e-4 --r 16 --eval-every 100]

Every record starts with the same boot prefix (system prompt + 18 tools, 1917 tokens). A step runs that prefix once
(batch 1, with the current LoRA weights, since its state depends on them), repeats its cache over the batch and runs
the record suffixes (right padded: no real token ever sees a pad, so no mask is needed). `probe` checks that this
gives the same loss and gradients as running each full sequence alone (with --prefix-grad; it matches within bf16
noise). Training default: no gradient through the prefix (its graph does not fit 16 GB next to a useful batch), so
the loss is exact and the gradient is truncated at the prefix state.

Validation: a split carved from TRAIN by a hash of the record id (val.ids written to DIR), never EVAL. Metrics: mean
completion loss and teacher-forced exact match (every completion token is the argmax; equal to greedy decoding of the
whole completion). Checkpoint choice: best exact match, then lowest loss; adapters of every eval are saved."""
import argparse, gc, hashlib, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["probe", "train"])
ap.add_argument("--model-dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="out")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout; > 0 keeps a copy of every adapted input (OOM at 16 GB)")
ap.add_argument("--val-pct", type=float, default=5.0)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--max-val", type=int, default=0, help="cap the validation records (0 = all)")
ap.add_argument("--max-suffix", type=int, default=900)
ap.add_argument("--tok-budget", type=int, default=640, help="padded suffix tokens per batch")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--init-adapter", default="", help="start from this LoRA checkpoint (T111 RFT) instead of a new adapter")
ap.add_argument("--stop-at", type=int, default=0, help="stop after this step (the schedule stays that of the full run)")
ap.add_argument("--grad-ckpt", action="store_true", help="T117 (4B on 16 GB): recompute each decoder layer in backward "
                "instead of keeping its activations; the cache writes of the suffix pass are made non-mutating so the replay "
                "sees the same prefix state")
ap.add_argument("--prefix-grad", action="store_true", help="backprop through the boot prefix too (exact, but its graph "
                "takes about 8 GB: OOM at 16 GB beyond tiny batches); default: the prefix runs with the current LoRA weights "
                "and no gradient, the suffix with gradient (truncated gradient, exact loss)")
a = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

dev = "cuda"
torch.manual_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.model_dir)
rows = [json.loads(l) for l in open(a.data) if l.strip()]
# the shared boot prefix: the longest common prefix of the prompts, cut after its last <|im_end|>\n
pre = os.path.commonprefix([r["prompt"] for r in rows[:500]])
pre = pre[:pre.rindex("<|im_end|>\n") + len("<|im_end|>\n")]
assert all(r["prompt"].startswith(pre) for r in rows)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
P = enc(pre)
print(f"records {len(rows)}, boot prefix {len(P)} tokens", flush=True)


def item(r):
    s, c = enc(r["prompt"][len(pre):]), enc(r["completion"])
    return dict(id=r["id"], ids=s + c, n_comp=len(c))


def is_val(i):
    return int(hashlib.sha1(i.encode()).hexdigest()[:8], 16) % 10000 < a.val_pct * 100


data = [item(r) for r in rows]
long_ = [d for d in data if len(d["ids"]) > a.max_suffix]
data = [d for d in data if len(d["ids"]) <= a.max_suffix]
val = [d for d in data if is_val(d["id"])]
trn = [d for d in data if not is_val(d["id"])]
if a.max_val:
    val = random.Random(1).sample(val, min(a.max_val, len(val)))
print(f"train {len(trn)}, val {len(val)}, dropped over {a.max_suffix} suffix tokens: {len(long_)}", flush=True)

model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16).to(dev)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]
cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS, bias="none")
if a.init_adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
else:
    model = get_peft_model(model, cfg)
model.print_trainable_parameters()
inner = model.base_model.model  # Qwen3_5ForCausalLM
body, head = inner.model, inner.lm_head
if a.grad_ckpt:  # our own wrapper: HF's drops the cache under checkpointing, which the shared prefix needs
    for lyr in body.layers:
        lyr.forward = (lambda *ar, _f=lyr.forward, **kw: checkpoint(_f, *ar, use_reentrant=False, **kw)
                       if torch.is_grad_enabled() else _f(*ar, **kw))
Pt = torch.tensor([P], device=dev)


def rep(cache, B):
    """Repeat every batch-1 tensor of every cache layer B times (KV of the full-attention layers, conv and recurrent
    states of the linear ones, held in tensors, lists or dicts)."""
    ex = lambda x: x.expand(B, *x.shape[1:]).clone() if torch.is_tensor(x) and x.dim() and x.shape[0] == 1 else x
    for L in cache.layers:
        for k, v in list(vars(L).items()):
            if torch.is_tensor(v):
                setattr(L, k, ex(v))
            elif isinstance(v, list):
                setattr(L, k, [ex(x) for x in v])
            elif isinstance(v, dict):
                setattr(L, k, {kk: ex(x) for kk, x in v.items()})
        # the suffix pass must not write the states back in place (HF copies into static buffers, which breaks
        # autograd: the chunk kernel saved them); nothing reads the cache after the suffix pass
        if hasattr(L, "update_recurrent_state"):
            # no reference back to L (a cycle would keep every step's cache alive until Python's gc runs: OOM)
            L.update_conv_state = lambda cs, state_idx=0, _c=L.conv_states, **kw: torch.cat([_c[state_idx], cs], -1)
            L.update_recurrent_state = lambda rs, state_idx=0, **kw: rs
        if torch.is_tensor(getattr(L, "keys", None)) and L.keys.numel():
            # full attention: return prefix + suffix KV without storing it, so a checkpoint replay sees the same prefix
            L.update = lambda k, v, *ar, _k=L.keys, _v=L.values, **kw: (torch.cat([_k, k], -2), torch.cat([_v, v], -2))


def batch_loss(batch, share=True):
    """Sum of completion token losses, number of completion tokens, exact-match count."""
    B = len(batch)
    L = max(len(d["ids"]) for d in batch)
    ids = torch.full((B, L), tok.pad_token_id or 0, device=dev)
    for i, d in enumerate(batch):
        ids[i, :len(d["ids"])] = torch.tensor(d["ids"], device=dev)
    if share:
        with torch.set_grad_enabled(torch.is_grad_enabled() and a.prefix_grad):
            o = body(input_ids=Pt, use_cache=True)
        cache = o.past_key_values
        rep(cache, B)
        pos = torch.arange(len(P), len(P) + L, device=dev)[None].expand(B, L)  # get_seq_length reads a linear layer: 0
        h = body(input_ids=ids, cache=cache, position_ids=pos, use_cache=True).last_hidden_state
        last_pre = o.last_hidden_state[:, -1:].expand(B, 1, -1)  # predicts the first suffix token (a prompt token: no loss)
        h = torch.cat([last_pre, h], 1)  # h[:, j] predicts ids[:, j]
    else:
        assert B == 1
        full = torch.cat([Pt, ids], 1)
        h = body(input_ids=full, use_cache=False).last_hidden_state[:, len(P) - 1:]
    tot, n, em = 0.0, 0, 0
    for i, d in enumerate(batch):
        s, e = len(d["ids"]) - d["n_comp"], len(d["ids"])
        tg = ids[i, s:e]
        if torch.is_grad_enabled():  # fp32 logits (vocab 248k): 128 positions at a time, recomputed in backward
            for c in range(s, e, 128):
                tc = ids[i, c:min(e, c + 128)]
                tot = tot + checkpoint(lambda hs, tc=tc: F.cross_entropy(head(hs).float(), tc, reduction="sum"), h[i, c:min(e, c + 128)], use_reentrant=False)
        else:
            lg = head(h[i, s:e]).float()
            tot = tot + F.cross_entropy(lg, tg, reduction="sum")
            em += int((lg.argmax(-1) == tg).all())
        n += d["n_comp"]
    return tot, n, em


def batches(xs, bs, rng):
    """Length buckets (little padding), at most bs records and --tok-budget padded suffix tokens per batch: the
    prefix graph takes most of the 16 GB, so long suffixes go in smaller batches."""
    xs = sorted(xs, key=lambda d: len(d["ids"]))
    bl, cur = [], []
    for d in xs:
        if cur and (len(cur) == bs or (len(cur) + 1) * len(d["ids"]) > a.tok_budget):
            bl.append(cur); cur = []
        cur.append(d)
    bl.append(cur)
    rng.shuffle(bl)
    return bl


@torch.no_grad()
def evaluate():
    model.eval()
    tot, n, em = 0.0, 0, 0
    for b in batches(val, a.bs, random.Random(0)):
        t, k, e = batch_loss(b)
        tot += float(t); n += k; em += e
    model.train()
    gc.collect(); torch.cuda.empty_cache()  # the eval batches fragment the allocator: training OOMed right after one
    return dict(val_loss=tot / n, val_em=em / len(val))


if a.mode == "probe":
    model.eval()
    for n_, p in model.named_parameters():  # a non-zero LoRA B so the check covers the adapter path
        if "lora_B" in n_:
            torch.nn.init.normal_(p, std=0.02)
    smp = random.Random(3).sample(trn, 4)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    for d in smp:
        t, k, _ = batch_loss([d], share=False); (t / k).backward()
    torch.cuda.synchronize()
    print(json.dumps(dict(probe="plain_speed", s_per_record=(time.time() - t0) / 4, peak_gb=torch.cuda.max_memory_allocated() / 2**30)), flush=True)
    lp = [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(); t, k, _ = batch_loss(smp); (t / k).backward()
    g1 = torch.cat([p.grad.flatten().float() for p in lp]); l1 = float(t / k)
    model.zero_grad(); tt, kk = 0.0, sum(d["n_comp"] for d in smp)
    for d in smp:  # one graph at a time (four full sequences do not fit together)
        t, k, _ = batch_loss([d], share=False); (t / kk).backward(); tt += float(t)
    g2 = torch.cat([p.grad.flatten().float() for p in lp]); l2 = tt / kk
    rel = float((g1 - g2).norm() / g2.norm())
    print(json.dumps(dict(probe="share_vs_plain", loss_share=l1, loss_plain=l2, grad_rel_diff=rel)), flush=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(lp, lr=1e-5)
    mid = sorted(trn, key=lambda d: len(d["ids"]))[len(trn) // 2:len(trn) // 2 + 64]  # median-length records
    for bs in (1, 4, 8, 16):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        bl = [mid[j * bs:(j + 1) * bs] for j in range(min(3, 64 // bs))]
        torch.cuda.synchronize(); t0 = time.time()
        for b in bl:
            t, k, _ = batch_loss(b); (t / k).backward(); opt.step(); opt.zero_grad()
        torch.cuda.synchronize()
        print(json.dumps(dict(probe="speed", bs=bs, suffix_tok=sum(len(d["ids"]) for d in bl[0]), prefix_grad=a.prefix_grad, s_per_step=(time.time() - t0) / len(bl),
                              peak_gb=torch.cuda.max_memory_allocated() / 2**30)), flush=True)
    sys.exit(0)

os.makedirs(a.out, exist_ok=True)
open(os.path.join(a.out, "val.ids"), "w").write("\n".join(d["id"] for d in val) + "\n")
lp = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(lp, lr=a.lr, weight_decay=0.0)
rng = random.Random(a.seed)
plan = []
for ep in range(math.ceil(a.epochs)):
    plan += batches(trn, a.bs, rng)
steps = int(len(batches(trn, a.bs, random.Random(0))) * a.epochs)
plan = plan[:steps]
warm = min(50, steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
log = open(os.path.join(a.out, "log.jsonl"), "a")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
r0 = evaluate()
r0.update(step=0, wall=time.time() - t0)
print(json.dumps(r0), flush=True); log.write(json.dumps(r0) + "\n"); log.flush()
best = None
oom = []
for s, b in enumerate(plan, 1):
    try:
        t, k, _ = batch_loss(b)
        (t / k).backward()
        torch.nn.utils.clip_grad_norm_(lp, 1.0)
        opt.step()
    except torch.OutOfMemoryError:  # a rare long batch: skipped and counted, the run goes on
        t = k = 1; oom.append((s, len(b), max(len(d["ids"]) for d in b)))
        opt.zero_grad(set_to_none=True); gc.collect()
        print(json.dumps(dict(step=s, oom_skipped=oom[-1])), flush=True)
    sched.step(); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache() if oom and oom[-1][0] == s else None
    if s % 20 == 0:
        print(json.dumps(dict(step=s, loss=float(t / k), lr=sched.get_last_lr()[0], wall=round(time.time() - t0))), flush=True)
    if s % a.eval_every == 0 or s == steps or s == a.stop_at:
        r = evaluate()
        r.update(step=s, wall=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
        model.save_pretrained(os.path.join(a.out, f"ckpt-{s}"))
        key = (r["val_em"], -r["val_loss"])
        if best is None or key > best[0]:
            best = (key, s)
            json.dump(dict(best_step=s, **r), open(os.path.join(a.out, "best.json"), "w"))
    if s == a.stop_at:
        break
print(json.dumps(dict(done=True, steps=steps, oom_skipped=len(oom), wall=time.time() - t0, best_step=best[1],
                      peak_gb=torch.cuda.max_memory_allocated() / 2**30)), flush=True)
