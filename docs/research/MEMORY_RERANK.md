# LLM rerank of the top-k memory hits (T123 spike)

Date: 2026-12-01. Question: after the embedder and design A (T72) rank the memory index, does the resident LLM
put the right entry first more often if it is asked which of the top k answers the query, with a "none" option?
Gate, set by the user: top-1 at least +8 points on the T69 held-out split, no-answer not worse, at most +1.5 s per
recall on the 2B.

All numbers are measured in the OS on the build box (QEMU/KVM, 8 vCPU; 6 GiB guest for the 2B q8, 8 GiB for the
4B q4), one VM at a time under the shared lock, unless marked **[E]**. Same commit, same model files for both
editions.

## Verdict

**No-go. Main stays unchanged.** The 2B, which the latency gate is about, fails on both counts:

- **2B**: best top-1 gain +5.3 points (k = 8, 77 to 83 of 114), at 1.65 s mean and 2.32 s p95 added per recall.
  The only configuration under 1.5 s on average, k = 3 (0.77 s, p95 1.21 s), gains +3.5.
- **4B**: k = 8 gains +8.8 points on held-out (77 to 87 of 114, no-answer 8/12 to 10/12), which alone would pass
  the accuracy part, but at 4.3 s mean (p95 6.1 s) per recall, and the same configuration gains +5.0 on the tune
  split. k = 5: +7.9 held-out, +1.7 tune, 3.0 s.
- The model fixes what design A's rules miss (owner, multi-hop, pointer, contradiction, table rows) and breaks
  some easy ones (paraphrase, sibling manual sections, temporal: it cannot see dates).
- Its "none" answer is not usable as the abstention rule alone: it also fires on 15 to 39 of the 114 answerable
  held-out queries, 8 to 24 of them right in main.

## What was measured

Held-out: 114 answerable and 12 no-answer queries of the T69 set. Main and the rerank come from the same run of
the same ISO: `/search` prints main's answer list first (it reproduces main's 77/114 on all 6 runs), then the
`[rerank]` line. Two rules for the model's answer:

- **keep**: a pick 1..k goes first; a "none" keeps main's order. No-answer = the slot floors abstain (cos 0.55 /
  0.40 BM25 over the first 4) or the model says none. This is the rule a kernel would run.
- **strict**: a "none" also counts as a miss on an answerable query (the model alone decides abstention).

top-3 is on the list under keep. Latency = the whole rerank call per `/search` (prompt, tokenize, prefill on an
extra stream, logits), measured with the TSC in the guest.

| edition | k | top-1 keep | gain | top-1 strict | top-3 | no-answer keep | no-answer, model alone | latency mean | p95 | prompt tok (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2B q8 | main | 77 (67.5%) | | | 89 | 8/12 | | | | |
| 2B q8 | 3 | 81 (71.1%) | +3.5 | 57 | 89 | 10/12 | 8/12 | **0.77 s** | 1.21 s | 126 |
| 2B q8 | 5 | 81 (71.1%) | +3.5 | 62 | 91 | 10/12 | 7/12 | 1.14 s | 1.68 s | 178 |
| 2B q8 | 8 | 83 (72.8%) | +5.3 | 67 | 94 | 10/12 | 8/12 | 1.65 s | 2.32 s | 255 |
| 4B q4 | main | 77 (67.5%) | | | 89 | 8/12 | | | | |
| 4B q4 | 3 | 81 (71.1%) | +3.5 | 72 | 89 | 11/12 | 11/12 | 2.15 s | 3.29 s | 126 |
| 4B q4 | 5 | 86 (75.4%) | +7.9 | 76 | 94 | 11/12 | 11/12 | 2.99 s | 4.41 s | 178 |
| 4B q4 | 8 | **87 (76.3%)** | **+8.8** | 79 | 97 | 10/12 | 10/12 | 4.32 s | 6.13 s | 255 |

Tune split (120 answerable, main 79; 13 no-answer, main 5), top-1 keep: 2B 80 / 80 / 85, 4B 85 / 81 / 85 for
k = 3 / 5 / 8. The held-out gains are not stable across splits (4B k = 5: +7.9 held-out, +1.7 tune), as T63 saw
with the 0.6B reranker; one query is 0.9 points.

One knob tuned on the tune split (`rerank-score`: the best of 1..k unless P(none) >= t, t on a grid from 0.5 to
"never"; no-answer = none or the floors), read on held-out: 2B 76 / 73 / 80 top-1 with 9 / 8 / 8 no-answer; 4B
78 / 76 / 81 with 9 / 11 / 10. Worse than keep: the threshold that helps abstention on tune costs top-1.

## Where the model helps and where it hurts

Held-out, the model's swaps under keep (fixed = main wrong, rerank right; broken = the reverse):

| edition, k | fixed | broken | "none" on answerable (right in main) |
|---|---|---|---|
| 2B, 3 | 8: multi-hop 3, owner 2, pointer 2, contradiction 1 | 4: paraphrase 2, temporal 1, sibling 1 | 39 (24) |
| 2B, 5 | 12: owner 3, multi-hop 3, pointer 2, contradiction 2, temporal 1, table 1 | 8: paraphrase 3, sibling 3, exact 1, temporal 1 | 31 (19) |
| 2B, 8 | 13: owner 4, multi-hop 3, pointer 2, table 2, contradiction 1, hub 1 | 7: paraphrase 2, temporal 2, multi-hop, owner, sibling | 26 (16) |
| 4B, 3 | 9: multi-hop 4, owner 2, contradiction 2, table 1 | 5: temporal 2, table 2, paraphrase 1 | 25 (9) |
| 4B, 5 | 16: multi-hop 5, owner 4, contradiction 2, table 2, pointer, temporal, raw | 7: temporal 3, exact, paraphrase, sibling, hub | 19 (10) |
| 4B, 8 | 17: multi-hop 6, owner 5, contradiction 2, table 2, pointer, hub | 7: temporal 2, exact, paraphrase, sibling, multi-hop, hub | 15 (8) |

- The fixes are the classes T72's rules do not reach: the model reads names and relations (the user's cat, not
  the sister's dog) and picks the second hop of a multi-hop question.
- The temporal breaks come from the prompt: it carries no dates, so the model cannot see which of two records is
  newer, and supersession had already chosen right ("che telefono ho?" moved to the older phone on the 2B). The
  sibling breaks move a manual section off the right one ("come spengo il computer?" off "Power off and reboot",
  "/hibernate discard" off "Hibernation" on the 2B).
- The 2B's P(none) is high whenever no candidate repeats the question's words ("posso prendere un caffe'
  normale stasera?" against the decaf note), on every class. The 4B says none less often as k grows.

## Kernel change (spike, branch only)

- `agentd::rerank(q, list, k)`: the top k rendered as the slot renders them (`render`, 200 characters each), one
  user turn: `Question: ...`, `Notes:` numbered 1..k, `Which note answers the question? Reply with its number
  only, or 0 if no note answers it.`, then the assistant prefix with an empty think block. It runs on extra
  stream 2 (multi.rs, memory lent by the snapshot pool, cleared at position 0: the conversation and the
  background consolidation on stream 1 are not touched), prefilled in blocks of 32 rows. The answer is the argmax
  over the logits of the tokens "0".."k" at the last position: constrained to an index by reading only those
  logits, one prefill and no decode step. The softmax over those k + 1 logits is printed.
- `!set rerank K` (0 = off, the default; 1..9; not in the settings list, so not in /help or the specs):
  `/search` prints its list (up to max(5, K) lines) and a `[rerank] K= pick= tok= us= p=` line. Recall and the
  slot are unchanged.
- `judge::exp` is public (the softmax reuses it).
- `tools/memeval.py`: `inos ISO OUTDIR [K]` types `!set rerank K` first; `rerank-score LOG [OUT]` scores main and
  the rerank from one transcript (keep, strict, top-3, no-answer, latency, the tuned P(none) knob).
  `tools/boottest.py`: `BOOT_TIMEOUT` (default 900 s; the 4B k = 8 run takes about 25 minutes).

Prefix reuse: the call starts at position 0 on its own stream instead of forking the conversation. A fork would
reuse the 1315-token boot prefix, but the system prompt is not needed for this question, the copy grows with the
conversation and a fork fails past 4096 positions. What the rerank prompt could cache is its fixed head, about 20
of 126 to 255 tokens [E: about 0.1 s on the 2B at the measured 160 to 180 tok/s, 0.3 s on the 4B]; no
configuration is that close to the gate.

## What would change the verdict

- Dates in the prompt (`[2026-11-03]` before each note) would remove the temporal breaks (2 to 3 queries per run).
  Untested.
- A faster 2B prefill: k = 8 on the 2B is +5.3 at 1.65 s; even free, it is short of +8.
- The 4B at k = 5 to 8 is in the accuracy range on held-out but not on tune, and costs 3 to 4.3 s per recall. If
  a recall that slow is acceptable for the 4B edition (one recall per new conversation, not per token), a fresh
  held-out set would be needed to confirm the gain before shipping it.

## Reproduce

```
make iso ISO=build/2b.iso; make iso MODEL=4b QUANT=q4 ISO=build/4b.iso                # build box
BOOT_TIMEOUT=3000 MEM=6G memeval.py inos build/2b.iso OUT K                           # under the VM lock; K = 3, 5, 8; MEM=8G for the 4B
memeval.py rerank-score OUT/timed.log OUT/rerank.json
```

Per-query results (main's list keys, the pick, P of "0".."k", tokens, microseconds): `docs/spikes/rerank-llm/`
(`2b-k3.json` ... `4b-k8.json`).
