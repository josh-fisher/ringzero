#!/usr/bin/env python3
"""T121 (GPU host): recover the T103 goal judge's LoRA adapter from its merged weights, as a PEFT folder.

  extract_lora.py --base DECIDER_0.8B_DIR --merged T103_MERGED_DIR --out LORA_DIR [--r 16] [--alpha 32]

T103 trained rank-16 LoRA on every nn.Linear of the 24 blocks and kept only the merged bf16 model. The difference
merged - base of each such matrix is (alpha / r) * B @ A plus bf16 rounding, so its rank-r SVD gives A and B back.
Writes adapter_model.safetensors and adapter_config.json (base Mapika/decider-0.8b) and checks the result: every
re-merged matrix against the merged one (max abs difference, share of identical bf16 values), and the logits of
base + adapter (PEFT) against the merged model on a few texts."""
import argparse, json, os
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--merged", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
a = ap.parse_args()
scale = a.alpha / a.r
dev = "cuda" if torch.cuda.is_available() else "cpu"

fb = safe_open(os.path.join(a.base, "model.safetensors"), "pt")
fm = safe_open(os.path.join(a.merged, "model.safetensors"), "pt")
assert set(fb.keys()) == set(fm.keys())
ad, targets, same, tot, worst = {}, set(), 0, 0, 0.0
for k in sorted(fb.keys()):
    wb, wm = fb.get_tensor(k), fm.get_tensor(k)
    if ".layers." not in k or not k.endswith(".weight") or wb.dim() != 2:
        assert torch.equal(wb, wm), f"{k} changed but is not a block matrix"
        continue
    d = wm.to(dev).float() - wb.to(dev).float()
    U, S, Vh = torch.linalg.svd(d, full_matrices=False)
    r = min(a.r, S.numel())
    B = (U[:, :r] * S[:r]) / scale
    A = Vh[:r]
    back = (wb.to(dev).float() + scale * (B @ A)).to(wb.dtype)
    same += int((back == wm.to(dev)).sum()); tot += wm.numel()
    worst = max(worst, float((back.float() - wm.to(dev).float()).abs().max()))
    # model.language_model.layers.N.X.weight -> base_model.model.model.layers.N.X.lora_{A,B}.weight (PEFT names)
    p = "base_model.model.model." + k.split("model.language_model.", 1)[1][: -len(".weight")]
    ad[p + ".lora_A.weight"] = A.to(torch.bfloat16).cpu().contiguous()
    ad[p + ".lora_B.weight"] = B.to(torch.bfloat16).cpu().contiguous()
    targets.add(k.split(".")[-2])
n = len(ad) // 2
print(f"extracted {n} matrices, rank {a.r}, targets {sorted(targets)}; re-merged: {same / tot:.4%} of values "
      f"identical, max abs difference {worst:.3g}", flush=True)
assert n == 186, n

os.makedirs(a.out, exist_ok=True)
save_file(ad, os.path.join(a.out, "adapter_model.safetensors"))
json.dump({"peft_type": "LORA", "base_model_name_or_path": "Mapika/decider-0.8b", "r": a.r, "lora_alpha": a.alpha,
           "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
           "target_modules": sorted(targets), "task_type": "CAUSAL_LM"},
          open(os.path.join(a.out, "adapter_config.json"), "w"), indent=2)

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained(a.merged)
texts = ["Context:\nUser: write hello to /tmp/a.txt\nCall: write_file /tmp/a.txt -> wrote 5 bytes\n",
         "Context:\nUser: how much free memory is there?\nCall: read_file /proc/meminfo -> MemFree: 812 MiB\n",
         "The quick brown fox jumps over the lazy dog."]
ids = [torch.tensor([tok(t)["input_ids"]], device=dev) for t in texts]
with torch.no_grad():
    m = AutoModelForCausalLM.from_pretrained(a.merged, dtype=torch.bfloat16).to(dev).eval()
    lm = [m(i).logits[0].float() for i in ids]; del m
    p = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16), a.out).to(dev).eval()
    lp = [p(i).logits[0].float() for i in ids]
top1 = sum(int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(lm, lp)) / sum(x.shape[0] for x in lm)
diff = max(float((x - y).abs().max()) for x, y in zip(lm, lp))
print(f"logit check, base + adapter vs merged: top-1 agreement {top1:.4%}, max abs logit difference {diff:.3g}")
