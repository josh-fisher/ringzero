# Memory recall: query prefix, BM25 fusion, index-time question keys (T127 spike)

Date: 2026-12-01. Question (docs/research/RELIABILITY_SCAN.md row 5): does any of three write-time or zero-cost
changes lift held-out top-1 by at least 8 points over main (77/114 in the OS) without hurting no-answer (8/12) or
adding more than 0.2 s per query?

## Verdict

**No-go. Main stays unchanged.** No step beats main on the held-out split, so no kernel port was made.

| step | held-out top-1 | vs main | no-answer | query cost | remember cost |
|---|---|---|---|---|---|
| main (design A as ported, host) | 79/114 (69.3%) | | 8/12 | | |
| 1. Instruct prefix | already in main | 0 | 8/12 | 0 | 0 |
| 2. BM25 fused on every query | 65/114 (57.0%) | -14 | 7/12 | about 0 | 0 |
| 3. question and fact keys | 68/114 (59.6%) | -11 | 5/12 | about 0 | 1.6 to 1.8 s [E] + 0.2 s [E] |
| 3, keys at -0.10 and the floor on the note's own vector (best on tune) | 74/114 (64.9%) | -5 | 8/12 | about 0 | same |
| 2 + 3 | 60/114 (52.6%) | -19 | 3/12 | about 0 | same |

All rows are the host scorer (`memeval.py ported`, Qwen3-Embedding-0.6B fp32 on a GPU host's CPU, keys written by
the stock Qwen3.5-2B in bf16 on that host's GPU). The host scorer gives 79/114 for main where the OS gives 77/114,
so it is a close proxy. The 2B and 4B editions share the embedder and the ranking, so steps 1 and 2 cannot differ
between them; step 3 was measured with the 2B's keys only.

## Notes per step

1. **Instruct prefix.** `embed.rs` already sends queries as `Instruct: {TASK}\nQuery:{q}` and documents bare, the
   format of the Qwen3-Embedding model card. Nothing to add.
2. **BM25 fusion.** main fuses BM25 by reciprocal rank fusion only behind a gate (identifier-like query, or a
   strong top BM25 hit). Fusing on every query lets shared common words reorder the embedding ranking: -14.
3. **Question keys.** Per memory and file chunk the 2B wrote 4.0 lines on average (questions, then facts), each
   embedded as an extra vector of that entry; the best vector stands for the entry, deduplicated before the
   24-hit cut. Held-out, the keys fix 1 query (sibling) and break 6 (para, exact, temporal, contradiction,
   multi-hop, table). The 2B writes generic or invented questions ("Where does my sister live?" on a note about a
   meeting, "How old is my brother?"), copies the prompt's example into unrelated notes (12 of 163), and those
   lines outrank the right note. Questions also resemble no-answer queries, so abstention falls 8/12 to 5/12
   unless the floor reads the note's own vector. A penalty on key rows, tuned on the tune split (+3 there at
   0.10), still loses 5 on held-out.

Remember cost of step 3: prompt 121 tokens for a note, 155 for a file chunk, 37 out (medians); 1.0 s on the GPU
host, **1.6 s for a note and 1.8 s for a chunk in ring 0 on the 2B [E]** (213 tok/s prefill, 36 tok/s decode),
plus about 0.2 s [E] to embed the 4 lines. Not measured in the OS, nor for the 4B, because the step fails on
accuracy first.

## Reproduce

```
memeval.py qkeys qk.json                                      # GPU host, about 3 min
memeval.py --qkeys qk.json embed vec.json                     # about 2.5 min
memeval.py --qkeys qk.json ported vec.json docs/spikes/memab/config.json -
```

The 2B's lines: `docs/spikes/memkeys/qk.json`.
