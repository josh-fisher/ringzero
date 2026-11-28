# Embedder fine-tune for memory recall: data v2, training run and gate (T75)

Date: 2026-11-28. Task T75 of E2 (memory recall 95%+), after T74 (docs/research/EMBEDDER_FT_PLAN.md). Numbers are
measured unless marked **[E]**. Every model job ran on one GPU host of the fleet (RTX 3080 Laptop, 16 GB); no
model ran on the Mac or on the build box. Raw JSON: `docs/spikes/embft/v2/result/`.

## Summary

- **No-go for a kernel port.** The fine-tune lifts T69 held-out answerable top-1 with design A from 79/114 (69.3%,
  95% Wilson CI 60.3 to 77.0) to 85/114 (74.6%, CI 65.9 to 81.7): the intervals overlap (12 queries won, 6 lost).
  No-answer improves (8/12 to 10/12). But the gate fails (general retrieval and agreement), and on the
  style-shift set the gain is +2 (60/85 to 62/85), a third of the T69 gain, under the required half.
- **The risk the user named is what we see.** The model learns the memory classes (temporal, owner, raw, hub all
  up on T69) and loses general retrieval: SQuAD top-1 drops 9.6 points in English and 3.0 in Italian, base
  agreement 0.78 (gate wants 0.90). On the style-shift set the gain does not carry: spoken messages 36/49 for
  both models, messages with context first 24/36 to 26/36.
- **Data v2** (committed, 5.6 MB): 9,476 records, 6,796 English (71.7%) and 2,680 Italian (28.3%), queries
  written by a local model in 20 registers and checked by it and by rules. Diversity against T74: distinct-2
  over queries 0.126 to 0.423, distinct-3 0.174 to 0.660, distinct skeletons 341 to 8,760; largest query
  template 4.98% (T74) to 0.21%, largest 3-word prefix 5.24% to 3.0%. Removed: 3,973 exact and 376 near
  duplicates, 304 records over the 3% template cap, 1,092 leaks. Hard leaks in the committed data: 0 of 9,476,
  against T69 and against the style-shift set.
- **Generator model**: Qwen/Qwen3.5-4B (revision 851bf6e), bf16 on the GPU, Apache-2.0. Nothing stronger fits
  16 GB in bf16 (the 9B class needs about 18 GB [E]).
- **Training**: LoRA r 16 as in the plan, 3 epochs, 801 steps, rc 0, 45 min 59 s wall (train loop 2,753 s), peak
  VRAM 2.82 GB (PyTorch allocated), host RSS 3.3 GB. Checkpoint chosen on the validation split of the training
  data: step 540 (epoch 2), validation top-1 0.301 (base) to 0.559.

## Phase 1: data v2

Pipeline (`tools/embft/`): `gen_data.py items` (the memory side, pure Python, seed 7), `paraphrase.py` (GPU
host: messages, a yes/no check of each message, record rewrites), `gen_data.py build` (filters, dedup, caps,
split), `quality.py` (report, samples). The T74 data in `docs/spikes/embft/` is kept as the baseline.

**Memory side.** 120 synthetic personas, 11 classes, 5,232 items (at most 600 per class): each item is a
positive, 3 hard negatives that carry the class's trap (the same attribute of another person, the older record,
the sibling help section, the episode that read the file), a plain description of what to ask, the tokens a
query must keep (a host name, a relation, a person) and the answer tokens it must not contain. Compared with
T74: 11 user attributes instead of 4, 12 relations, 8 file kinds, 4 table kinds, 5 temporal and 5 correction
kinds, 36 help sections in 12 families instead of 21 in 7, 36 raw notes instead of 20. Records are written in
the four agentd formats with the language picked at random; then the local model rewrote 4,402 user records
([fact], [said]) in other words, 2,846 rewrites kept (names, numbers, dates, the person and the first person
all kept, checked by rule; 387 more failed the check that the record stays the same person's), and each record text uses its rewrite with probability 1/2 on positives and
negatives alike, so a reworded text is not a cue for the positive.

**Query side.** One prompt per item asks for 6 messages, each in a given language (English 72%, Italian 28%),
register and user persona: 12 English registers (casual phone typing, formal, fragment, command, indirect,
non-native, long with a reason, in a hurry, neutral, chatty, keyword search, British relaxed), 6 Italian, 3
very short ones for the hub class, 18 personas (retired teacher, nurse on night shifts, teenager, truck driver
and so on). Rule noise on 15% of the messages (one typo, lowercase, no final punctuation). The same model then
judged each message (a clear request for the item's information, one language, no meta talk): 5,234 of
31,242 answered no and were dropped. Rule filters: must and answer tokens, second person about the user's
things ("what do you do"), meta talk ("spelling mistake"), and the two style-shift registers (spoken fillers
and self-corrections, more than one sentence). The language of a message is detected from function words, not
taken from the prompt.

| class | train | dev | EN | IT |
|---|---|---|---|---|
| para | 868 | 107 | 696 | 279 |
| exact | 862 | 108 | 659 | 311 |
| pointer | 869 | 92 | 704 | 257 |
| sibling | 716 | 116 | 605 | 227 |
| hub | 470 | 43 | 339 | 174 |
| owner | 888 | 75 | 708 | 255 |
| raw | 335 | 58 | 287 | 106 |
| table | 885 | 84 | 664 | 305 |
| temporal | 881 | 94 | 716 | 259 |
| contradiction | 868 | 95 | 715 | 248 |
| multihop | 877 | 85 | 703 | 259 |
| **all** | **8,519** | **957** | **6,796** | **2,680** |

(From `docs/spikes/embft/v2/stats.json`.) Dev
holds whole personas (persona id ending in 9) and, for the shared help sections and raw notes, whole sections
and notes.

### Quality gates (report: `docs/spikes/embft/v2/quality.txt`, `quality.json`)

| metric | T74 | v2 |
|---|---|---|
| records | 3,972 | 9,476 |
| English / Italian | 1,956 / 2,016 | 6,796 / 2,680 |
| unique queries | 825 | 9,051 |
| mean words per query | 5.6 | 9.4 |
| distinct-1 / 2 / 3, queries | 0.057 / 0.126 / 0.174 | 0.110 / 0.423 / 0.660 |
| distinct-1 / 2 / 3, positives | 0.045 / 0.143 / 0.188 | 0.077 / 0.230 / 0.311 |
| distinct query skeletons | 341 | 8,760 |
| largest skeleton | 4.98% ("che piano ha X") | 0.21% ("where do X live") |
| largest 3-word prefix | 5.24% ("dove vive adesso") | 3.0% ("i was wondering", capped) |
| largest 2-word prefix (reported, not capped) | 7.68% | 5.52% ("could you") |

Distinct-n is measured on random samples of 2,000 records (mean of 5 draws), so the two sets compare at the same
size. A skeleton is the query with capitalized words, numbers and identifiers masked. The cap removes records
until no skeleton and no 3-word prefix holds more than 3% (the 3% cap): 304 removed. Dedup: 3,973 exact (same query, same
positive; most are the seeds repeated across items) and 376 near duplicates (MinHash over character 4-grams,
Jaccard at least 0.8, within the same positive).

**Disjointness** (`check_disjoint.py`, now with the style-shift questions as eval questions): 0 hard leaks of
9,476 (`disjoint.txt`). Dropped by the build as leaks: 887 for an eval entity word (the model wrote names such as
"Roma" or "Amazon"), 57 equal to an eval question, 94 sharing a 6-gram with one, 54 sharing an 8-gram with an
eval entry. Short frames still overlap, as in T74 (owner 35% of questions share a 3-gram with an eval question,
6% a 4-gram).

**Manual review file**: `docs/research/embft_samples.md`, 50 records, round-robin over the classes. What a
reader will find there: most messages are natural; the model's weak spots survive in a few percent of them
(a relation word in both languages, "my uncle zio"; vague messages, "when is it coming?"; very short hub
messages that a human would not send).

### Style-shift set

`tools/embft/style_shift.py`, 91 queries (85 answerable, 6 no-answer) written by hand over the T69 corpus:
52 spoken (speech-to-text style: lowercase, no punctuation, um/uh/ehm, "no wait", "anzi"; 42 English, 10
Italian; 49 answerable) and 39 buried (the question after one or more sentences about the user's situation;
32 English, 7 Italian; 36 answerable). The generator rejects both registers, so neither appears in training. No query copies a
T69 question (checked). It is never trained on; `docs/spikes/embft/v2/style_shift.json`.

## Phase 2: training

`train.py` now scores the validation split every 90 steps and at each epoch end: each dev query ranks its
positive among every distinct dev text (positives and negatives), and the best validation top-1 (MRR breaks a tie) is the
checkpoint that is merged and saved. `--max-minutes` and `--resume` split a run over two fleet jobs; this one
fit in one.

| step | epoch | val top-1 | val MRR@10 |
|---|---|---|---|
| 0 (base) | 0 | 0.301 | 0.406 |
| 90 | 0.34 | 0.547 | 0.655 |
| 270 | 1.01 | 0.537 | 0.656 |
| 540 (chosen) | 2.02 | 0.559 | 0.673 |
| 801 | 3.0 | 0.559 | 0.671 |

Validation saturates by step 90; the para and hub classes stay low in validation (0.08 and 0.07) because every
dev persona has a record of the same kind ("[fact] job: ...") and the pool mixes personas, so those classes have
no single right answer there. Config: lr 1e-4, 10% warm-up, linear decay, batch 32 with 3 hard negatives and
in-batch negatives (160 texts per step), temperature 0.05, bf16, gradient checkpointing.

Checkpoint (not committed): `~/fleet-work/rz75/ckpt/embft-v2/` on the GPU host (merged bf16 Qwen3Model,
tokenizer, `train_log.json`; a copy of the log is in `result/train_log.json`).

## Phase 3: gate and measurements

All in one job, `tools/embft/eval_job.sh` (24 min, host RSS 6.5 GB): the gate on the GPU, then `memeval.py` on
the CPU in fp32 (the T69 reference path) for base and fine-tune, on T69 and on the style-shift set. The base
re-embedded on this host gives 79/114, the T72 number exactly.

### Embedder gate (`result/gate.json`)

| check | base | fine-tuned | threshold [E] | pass |
|---|---|---|---|---|
| SQuAD v1.1 dev, English, top-1 (1,000 q, 2,067 paragraphs) | 68.6% | 59.0% | drop at most 2 points | no |
| SQuAD v1.1 dev, English, MRR@10 | 0.775 | 0.699 | drop at most 0.02 | no |
| SQuAD-it test, Italian, top-1 (1,000 q, 2,010 paragraphs) | 56.6% | 53.6% | drop at most 2 points | no |
| SQuAD-it test, Italian, MRR@10 | 0.673 | 0.635 | drop at most 0.02 | no |
| repo prose, heading to section top-1 (240 pairs) | 10.8% | 12.1% | drop at most 2 points | yes |
| repo prose, MRR@10 | 0.181 | 0.185 | drop at most 0.02 | yes |
| agreement with the base, mean (min) | 1.0 | 0.782 (0.292) | at least 0.90 | no |
| T69 no-answer right, kernel floors | 12/25 | 20/25 | not below base | yes |
| T69 median top-1 cosine | 0.635 | 0.609 | within 0.05 | yes |
| T69 held-out top-1, kernel ranking (information) | 51/114 | 73/114 | | |

Public sets: SQuAD v1.1 dev (English, CC BY-SA 4.0, rajpurkar.github.io/SQuAD-explorer) and SQuAD-it test
(Italian, CC BY-SA 4.0, github.com/crux82/squad-it), question to paragraph over every paragraph of the file,
1,000 questions each (seed 7); file checksums in `result/pub.sha256`. **Gate: fail.**

### T69 with design A, held-out once (`result/t69_base.json`, `t69_ft.json`)

Frozen config A of T70 "as ported" (the kernel's semantics, `memeval.py ported`), the vectors the only change.
Top-1 (top-3); no-answer = right abstentions.

| class | n | base | fine-tuned |
|---|---|---|---|
| para | 27 | 27 (27) | 24 (25) |
| exact | 6 | 6 (6) | 6 (6) |
| pointer | 9 | 7 (9) | 6 (8) |
| sibling | 11 | 6 (7) | 6 (6) |
| hub | 6 | 3 (3) | 5 (5) |
| owner | 10 | 4 (6) | 7 (9) |
| raw | 7 | 5 (6) | 7 (7) |
| table | 7 | 4 (5) | 5 (6) |
| temporal | 12 | 8 (10) | 10 (11) |
| contradiction | 7 | 6 (7) | 5 (6) |
| multihop | 12 | 3 (5) | 4 (8) |
| noanswer | 12 | 8 | 10 |
| **answerable** | 114 | **79 (91), 69.3%, CI 60.3 to 77.0** | **85 (97), 74.6%, CI 65.9 to 81.7** |

12 held-out queries won and 6 lost (two-sided sign test p = 0.24). All 234 answerable: 156 to 179. The in-OS
base is 77/114 (docs/M_MEMA_RESULT.md); the fine-tune was not run in the OS (no export, as asked).

### Style-shift set, design A (`result/ss_base.json`, `ss_ft.json`)

| class | n | base | fine-tuned |
|---|---|---|---|
| para | 22 | 19 | 18 |
| exact | 1 | 1 | 1 |
| pointer | 6 | 3 | 4 |
| sibling | 3 | 3 | 1 |
| hub | 3 | 0 | 2 |
| owner | 8 | 5 | 6 |
| raw | 9 | 9 | 8 |
| table | 7 | 6 | 5 |
| temporal | 10 | 8 | 10 |
| contradiction | 8 | 5 | 6 |
| multihop | 8 | 1 | 1 |
| noanswer | 6 | 5 | 6 |
| **answerable** | 85 | **60, 70.6%, CI 60.2 to 79.2** | **62, 72.9%, CI 62.7 to 81.2** |
| spoken | 49 | 36 | 36 |
| buried | 36 | 24 | 26 |

11 won, 9 lost. Gain +2 against +6 on T69: 0.33 of the T69 gain.

## Decision

| condition | result | holds |
|---|---|---|
| held-out answerable top-1 improves beyond the CI overlap | 79 to 85/114, intervals (60.3, 77.0) and (65.9, 81.7) overlap | no |
| no-answer does not get worse | 8 to 10/12 | yes |
| the gate passes | general retrieval and agreement fail | no |
| style-shift gain at least half the T69 gain | +2 vs +6, 0.33 | no |

**No-go.** Nothing was exported and the kernel is untouched, so there is no port plan. The checkpoint stays on
the host for reference.

What the run says about the next step (not done here):

- The memory classes respond to training (temporal, owner, raw, hub), but at the size of T69 the gain is inside
  the noise, and part of it comes from the general space moving (agreement 0.78, SQuAD down). A second run
  should keep the model closer to the base: general retrieval pairs mixed into each batch (SQuAD train is CC
  BY-SA 4.0, so it can be used), a lower rank or learning rate, or a distillation term toward the base
  vectors; then the gate decides, with T69 scored once.
- Validation saturates by step 90 (epoch 0.34): the run is about 9 times longer than the data needs.
- The para class lost 3 easy T69 queries (27 to 24), the clearest sign of drift on queries the base already got.
- Spoken messages gain nothing: if the user's speech-to-text path matters, it needs its own data, which this
  test set must not become.

## Reproduce

```
gen_data.py items work/items.jsonl                       # 5,232 items and notes.jsonl, deterministic (seed 7)
paraphrase.py work/items.jsonl work/notes.jsonl work/para --batch 64     # GPU host, about 1 h 50 min in 3 jobs
gen_data.py build work/items.jsonl work/para docs/spikes/embft/v2         # the committed train.jsonl and dev.jsonl
quality.py report docs/spikes/embft/v2 --baseline docs/spikes/embft
check_disjoint.py docs/spikes/embft/v2
train.py --data docs/spikes/embft/v2 --out ckpt/embft-v2 --epochs 3 --val-every 90 --max-minutes 50 --resume
eval_job.sh ckpt/embft-v2
```

GPU sampling is not bit-reproducible, so the model's raw outputs are committed (`docs/spikes/embft/v2/
para_raw.tgz`: messages, verdicts, rewrites, run stats); `build` on them gives the committed files
(`SHA256SUMS`). Model time: messages 5,122 s (31,392 asked, 31,242 parsed), checks 994 s, rewrites 468 s; peak
VRAM 14.7 GB (batch 64, the PyTorch fallback of the model's convolution kernel; flash-linear-attention 0.6.0
installed for the rest).
