## 1. Weights
- [x] 1.1 Export the T103 merged model to .asmbin q8; parity of the letter readout against the HF model
## 2. Code
- [x] 2.1 Judge module next to the embedder (own context, boot check of the batched prefill)
- [x] 2.2 Judge and retry loop in the turn, with the safeguards; /proc/judge; `!set judge`; `/judge`
## 3. Measure
- [x] 3.1 EVAL v2 fast on the 4B q4 and the 2B q8, judge on and off; RAM; boot tests, rztest, selftest
## 4. Docs
- [x] 4.1 docs/research/GOAL_JUDGE_KERNEL.md, INFO.md, CHANGELOG.md
