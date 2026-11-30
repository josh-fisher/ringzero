# T118: 2B tool-call LoRA v3 (the chained regression)

Question: T111's v2 (step 400) beats stock 2B q8 on almost every class but loses chained (fast 7 -> 5 of 9, hand 1 ->
0 of 2): "write the free memory to FILE" reads FILE or /proc/devices instead of meminfo, then write_file. Do chained
records in TRAIN fix it without giving back the rest?

Short answer: RESULT

Numbers are measured unless marked **[E]**. Model jobs ran on a GPU host of the fleet (16 GB laptop GPU); the in-OS
runs ran on VM_HOST, one VM at a time, 6 guest cores. No model ran on the Mac. The sealed test split was not run.

## 1. Diagnosis

EVAL v2 chained has four families: cores then half of them for inference (cpuinfo, set_setting), a folder then its
first file (ls, cat), a file then its first line as a fact (cat, remember), free memory then a file (meminfo,
write_file). v2 loses three fast items against stock, and one hand item:

| item | stock | v2 step 400 |
|---|---|---|
| "can you check /notes and read the first one for me?" | ls, cat | cat /notes, ls |
| "vorrei sapere quanto spazio è rimasto quindi scrivi la memoria libera in FILE" | meminfo | cat FILE |
| "I was wondering if you could write the free memory to FILE" | meminfo, write_file | cat /proc/devices |
| hand: "guarda in notes slash vecchie e leggimi il file che c'è dentro" | ls, cat | cat a guessed file |

(v2 wins "diciameli i core e fai la metá", which stock gets wrong; both miss two more items.)

TRAIN v2.2 has 286 chained records, and they cover two of the four families only:

| TRAIN v2.2 chained | records |
|---|---:|
| cat (first call; read a file, remember its first line) | 152 |
| meminfo (first call; free memory to a file) | 70 |
| meminfo, write_file (next call) | 64 |
| ls then cat, cores then set_setting | 0 |

- **Read then write has one source.** Every record that reads something and writes it to a file reads meminfo. 
  At the stop step (400 of 1,653, about 1,600 records seen) that is about 22 examples [E].
- **T111 removed some of them.** 33 chained records of v2.1 are not in v2.2: 14 model-written `write_file` next
  calls the read-only judge flagged (rewrites that ask to *show* the free memory "in FILE"), 19 rule records trimmed
  for the model-written share. One flagged rewrite was relabeled into a read: "Fammi vedere la memoria libera
  in /notes/casa/lettera_nonna.txt" trains `cat /notes/casa/lettera_nonna.txt`, exactly the wrong reflex.
- **Reading the path in the message is reinforced elsewhere.** v2.2's relabels and counter-examples teach "a path in
  the message: cat it" (files_read, typo, unix_tree); with one source for read-then-write, the path wins.
- **No folder-then-file record**, so "check FOLDER and read the first one" reads the folder.

## 2. TRAIN v2.3 (`tools/lora2b/v23.py`)

From TRAIN v2.2: the one chained relabel above dropped; chained records added (src `fix`, templates, never EVAL
phrasings). Each request is three records: the first call (the read), the next call (write_file with the value read,
or cat of the first entry), and the final answer after both results, with no further call (section 3 says why the
third one is needed):

| source | records (IT + EN, 3 per request) |
|---|---:|
| meminfo (MemFree) | 129 |
| cpuinfo (core count or model) | 72 |
| uptime | 36 |
| cat /etc/hostname | 45 |
| cat /etc/os-release | 36 |
| cat /proc/version | 24 |
| cat a user file (its first line) | 42 |
| ls a folder, then cat its first file | 120 |

Eleven verbs per language (save, put, log, store, dump, record, note down, copy, grab, look up; salva, metti, annota,
registra, riporta, trascrivi...), targets in eight folders, polite and terse wrappers. ringzero has no /proc/loadavg,
so it is not a source. The T95 leak check dropped 2 of 170 requests (a 6-gram); a first build used three folders that
EVAL fixtures own and lost 134 records to the path check, and two file bodies named an EVAL person. Then 505 rule
records were trimmed, most template-like first, from 18 classes (2 to 39 each, none from chained), to hold the
model-written share.

| | TRAIN v2.2 | **TRAIN v2.3** |
|---|---:|---:|
| records | 9,912 | **9,910** |
| model-written | 4,956 = 50.0% | **4,955 = 50.0%** |
| chained records | 286 | **789** |
| read then write (first call, next call, final answer) | 134 (one source, no final answer) | **518** (seven sources) |
| folder then file | 0 | **120** |
| next calls / final answers (all classes) | 389 / 186 | **541 / 340** |
| target calls, validator failures | 9,571, 0 | **9,861, 0** |
| hard leaks vs EVAL and tooleval300 | 0 and 0 | **0 and 0** |

Data: `docs/spikes/lora2b-v3/train_v23.jsonl`, stats in `v23_stats.json`.

## 3. Training and the M7 gate

T111's recipe and scripts unchanged (`tools/lora2b/train.py`: lr 5e-5, rank 8, alpha 16, one-epoch cosine, stopped at
step 500, a checkpoint and validation every 50 steps; validation 5% of TRAIN by id hash, never EVAL). Same M7 corpus
(T111's docs tree, copied) and base snapshot. Two GPU hosts were used, so every number below names its host and has a
control measured on the same host and software: **GPU A** is T111's host (its training environment had been removed;
the same environment was copied from GPU B), **GPU B** the 16 GB laptop GPU where both trainings ran.

### Attempt 1: chains without a final answer

TRAIN v2.3 first build (two records per chain, 340 added; 9,910 records, 0 validator failures, 0 hard leaks). Run:
rc 0, 1,034 s, peak 8.3 GB. Drift (merged bf16 vs base bf16, GPU B): step 200 0.0160 / 93.97%, **250 0.0210 / 93.00%**,
300 0.0294 / 91.93% (fail). Step 250 merged q8: KLD 0.0212, top-1 92.97%, pass; exported, SHA-256 `dc6155c2...1d851240`.

In the OS (fast set, stopped after 44 items) the chained items were fixed: all three free-memory items read meminfo
and wrote MemFree. But after a tool result the model kept calling tools until the round limit: on those 44 items, 12
ran 5 to 10 calls (v2: 1), 150 calls in all against v2's 55. "look in /home/user and read me the first file" became
ls, cat, write_file (the same file back), cat, write_file...: unasked writes. Calls in
`docs/spikes/lora2b-v3/inos/v3s250-fast-partial-calls.txt`.

Cause: the build added 170 next calls and no final answer. TRAIN v2.2 has 389 next calls against 186 final answers,
and no final answer after two calls; the first build went to 548 against 177. The chains taught "after a result, call
again" and nothing taught "after the second result, answer". Fix: every chain also gets its final answer (the TRAIN
v2.3 of section 2, committed).

### Attempt 2: TRAIN v2.3 as committed

Run: rc 0, 1,039 s, peak 8.3 GB, validation 516 records.

| checkpoint | val exact match | bf16 KLD (GPU B) | top-1 | bf16 gate |
|---|---:|---:|---:|---|
| control: v2 step 400 | | 0.0263 | 92.42% | pass |
| v3, 250 | 74.6% | 0.0200 | 93.01% | pass |
| **v3, 300** | **76.4%** | 0.0238 | 92.79% | pass |
| v3, 350 | 76.0% | 0.0230 | 92.70% | pass |
| v3, 400 | 76.4% | 0.0268 | 91.99% | fail (stop) |

Validation exact match is on the v2.3 split, not comparable with v2's 79.1%. The deployed file decides (`gate.sh`,
GPU A, with v2 step 400 measured again on the same software as the control):

| GPU A | KLD | top-1 | PPL ref -> model | gate |
|---|---:|---:|---|---|
| stock 2B q8 vs base bf16 | 0.0011 | 97.85% | 10.882 -> 10.884 | pass |
| v2 step 400, merged q8 (same software) | 0.0267 | 92.18% | 10.882 -> 11.165 | pass |
| **v3 step 300, merged q8** | **0.0242** | **92.68%** | 10.882 -> 11.054 (+1.6%) | **pass** |
| v3 step 300, q8 vs its own bf16 (quantization only) | 0.0011 | 98.15% | | pass |

(T111's report gives v2 step 400 q8 as 0.0263 / 92.49% on GPU A with its earlier environment; on today's environment
the same file reads 0.0267 / 92.18%, so the gate margins compare within one environment only.) The candidate is
**step 300**: the best validation inside the gate, closer to the base than v2 on the same host and software (KLD
0.0242 vs 0.0267, top-1 92.68% vs 92.18%). Exported as `merged-ckpt-300-q8_0-v3.asmbin`, 2,015,746,176 bytes, SHA-256
`c93492ae60040aeb6eb93929c6432edd182e7ecc2bf0e0242f18c202e3b9e73d`. KLD results: `docs/spikes/lora2b-v3/kld/`
(`gpuA_`, `gpuB_` by host).

## 4. In the OS

INOS

## 5. Decision

DECISION

## Reproduce

```sh
python3 tools/lora2b/v23.py build docs/spikes/lora2b-v2/train_v22.jsonl train_v23.jsonl v23_stats.json
python3 tools/toolds2/validate.py train_v23.jsonl; python3 tools/toolds2/contam.py DIR_WITH_IT_AS_train.jsonl
python3 tools/toolds2/build.py export train_v23.jsonl lora_v23.jsonl
# GPU host (T111's scripts and M7 corpus):
python train.py train --model-dir HF2B --data lora_v23.jsonl --out run6 --epochs 1 --lr 5e-5 --r 8 --alpha 16 --eval-every 50 --stop-at 500
bash early.sh run6 250 300 350 400 450 500; bash gate.sh run6/ckpt-N
```
