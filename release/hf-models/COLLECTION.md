# Hugging Face collection "ringzero" (plan, T121)

Namespace `Pleistocene`, public, title `ringzero`. Description: "ringzero: an x86-64 OS with its language model in
ring 0. Images, engine files, fine-tuned models." `tools/release.sh` prints the exact commands (`hf collections
create ... --exists-ok`, then one `hf collections add-item` per repository, also `--exists-ok`, so a rerun is safe).

| Order | Item | Type | Note |
|---|---|---|---|
| 1 | `Pleistocene/ringzero` | model | bootable ISOs (both editions) and the engine's `.asmbin` files in `models/` |
| 2 | `Pleistocene/ringzero-qwen3.5-4b-systemist` | model | agent of the 4B edition (recommended), merged safetensors + `lora/` |
| 3 | `Pleistocene/ringzero-qwen3.5-2b-systemist` | model | agent of the 2B edition, merged safetensors + `lora/` |
| 4 | `Pleistocene/ringzero-decider-0.8b-judge` | model | goal judge, off by default, merged safetensors + `lora/` |

Not in the collection: the embedder (stock Qwen/Qwen3-Embedding-0.6B; its fine-tune was a no-go) and the training
data (not published for now). Order: `hf collections add-item` appends, so the commands run in this order. Each
model repository's card links back to the runtime repository and the GitHub project.
