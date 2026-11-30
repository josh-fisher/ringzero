# T117: 4B tool-call LoRA "systemist" (the T111 recipe on Qwen3.5-4B q4)

RESULTS_PENDING

## Gates, written before any 4B result was looked at

**M7 gate on the shipped file.** The 4B ships as q4 (`--q4 mlp,mlp_down`: MLP Q4_0, the other projections and
embed/lm_head Q8_0, .asmbin v4). Quantization alone already moves the model away from its bf16 weights, so the gate
counts only the drift the LoRA adds on top of it:

- control: stock 4B q4 against the base bf16, KLD `K0` and top-1 `T0` (tools/q4_kld.py, plan `q4=mlp+mlp_down`,
  T111's corpus settings);
- T111's allowance over its own control (2B: stock q8 KLD 0.0011, top-1 98.12%; gate KLD <= 0.04, top-1 >= 92%):
  **+0.0389 KLD and -6.12 points of top-1**;
- a checkpoint passes when its merged q4 against the base bf16 has **KLD <= K0 + 0.0389 and top-1 >= T0 - 6.12**.

The bf16 drift of each merged checkpoint against the base bf16 (no quantization) screens checkpoints in step order with
the same two thresholds; the final choice is the best validation exact match among checkpoints whose **q4 file**
passes.

**Ship gate (in the OS, against stock 4B q4 on the same ISO).** Pass when all hold:

- dev fast (380) and dev hand (132): first call right improves, with the 95% CI of the paired difference above 0;
- unasked writes (items whose label changes nothing) not above stock, on fast and on hand;
- no class loses more than 1 item beyond noise (fail: a class whose items lost minus items won, paired against stock, is 2 or more);
- no kernel crash.
