#!/usr/bin/env python3
"""T99 (GPU host): merge a LoRA checkpoint of train.py into a copy of the HF checkpoint, same tensor names and files.

  merge.py --base HF_DIR --adapter CKPT_DIR --out OUT_DIR [--check lora.jsonl]

W' = W + (alpha / r) * B @ A, computed in fp32 and stored in the base dtype (bf16), for every adapted matrix; every other
tensor (vision tower, MTP head, norms) is copied as is, so export_weights.py and q4_kld.py read OUT_DIR like the base.
--check: the merged model and the base + adapter (peft) must give the same completion loss on a few records."""
import argparse, glob, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check")
a = ap.parse_args()

cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]
ad = {}
with safe_open(os.path.join(a.adapter, "adapter_model.safetensors"), "pt") as f:
    for k in f.keys():
        ad[k] = f.get_tensor(k)
# base_model.model.model.layers.N.X.lora_A.weight -> model.language_model.layers.N.X.weight
pairs = {}
for k in ad:
    if ".lora_A." in k:
        name = k.replace("base_model.model.model.", "model.language_model.").replace(".lora_A.weight", ".weight")
        pairs[name] = (ad[k], ad[k.replace(".lora_A.", ".lora_B.")])
os.makedirs(a.out, exist_ok=True)
for f in os.listdir(a.base):
    if not f.endswith(".safetensors"):
        shutil.copy(os.path.join(a.base, f), os.path.join(a.out, f))
done = 0
for p in sorted(glob.glob(os.path.join(a.base, "*.safetensors"))):
    out, meta = {}, None
    with safe_open(p, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in pairs:
                A, Bm = pairs[k]
                t = (t.float() + scale * (Bm.float() @ A.float())).to(t.dtype)
                done += 1
            out[k] = t.contiguous()
    save_file(out, os.path.join(a.out, os.path.basename(p)), metadata=meta)
assert done == len(pairs), (done, len(pairs))
print(f"merged {done} matrices (scale {scale}) into {a.out}", flush=True)

if a.check:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch.nn.functional as F
    tok = AutoTokenizer.from_pretrained(a.base)
    rows = [json.loads(l) for _, l in zip(range(6), open(a.check))]
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]

    def loss(m):
        tot = n = 0
        for r in rows:
            p, c = enc(r["prompt"]), enc(r["completion"])
            with torch.no_grad():
                lg = m(torch.tensor([p + c], device="cuda")).logits[0, len(p) - 1:-1].float()
            tot += float(F.cross_entropy(lg, torch.tensor(c, device="cuda"), reduction="sum")); n += len(c)
        return tot / n
    m = AutoModelForCausalLM.from_pretrained(a.out, dtype=torch.bfloat16).cuda().eval()
    lm = loss(m); del m
    m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).cuda(), a.adapter).eval()
    lp = loss(m); del m
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).cuda().eval()
    lb = loss(m)
    print(json.dumps(dict(check="merge", loss_merged=lm, loss_peft=lp, loss_base=lb)), flush=True)
    assert abs(lm - lp) < 0.05 * max(lp, 0.05), "merged weights do not match the adapter"
