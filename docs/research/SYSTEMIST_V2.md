# T122: systemist v2, on-policy data from the dev failures of the 0.1.2 models

Question: 0.1.2 ships the 2B v2 (T111, step 400, q8) and the 4B systemist (T117, step 600, q4). Their weak spots on
EVAL v2 are chained requests (4B 11 of 16 turns right on the sealed split, stock 14), ask_user on the 2B, and 10 to 20
unasked writes per 722 items. T118 fixed chained on the 2B with chain records and paid for it in ask_user and
settings. Can records written for the failure patterns of the shipped models fix those spots without that trade?

Short answer: **partly.** Continuing each shipped adapter for a short stage on the 702 new records plus a
replay of the old TRAIN (stage c) fixes the chained family each model lost, keeps ask_user and settings, and does not
add unasked writes, on dev only. 2B (step 60, q8, M7 0.0268 / 92.17%): dev fast first call 346 -> 349 of 380, hand
112 -> 113 of 132, chained fast 5 -> 8, unasked writes 12 -> 10. 4B (step 200, q4, M7 0.0699 / 88.90% against a gate of
0.0756 / 86.12%): fast 358 -> 363, hand 120 -> 123, turn outcome +1.8 and +2.3 points (intervals touch 0), chained fully
right 7 -> 9, unasked writes 9 -> 9. Totals are level with 0.1.2 within noise; one new loss (a "delete it" after a read
now asks which file). A 1:1 replay (stage b) fixed chained too but doubled the 2B's unasked writes; training from
scratch on the new TRAIN could not reach v2's level inside the M7 gate. The verdict waits for T125.

Numbers are measured unless marked **[E]**. The final verdict needs a fresh held-out set (T125, the multi-step
benchmark); this report stops at the dev comparison. The sealed split was not run and not read: the failure patterns
come from the dev runs only. No model ran on the Mac.

## 1. Failure patterns (dev only)

`tools/lora2b/mine.py` on the in-OS dev runs of the shipped files (T111's `2bv-*`, T117's `4bs-*`), scored on the
current labels: every item whose turn outcome is wrong, or that writes where its label changes nothing.

| class | 2B v2 (fast + hand) | 4B systemist (fast + hand) | pattern |
|---|---:|---:|---|
| chained | 3 + 2 | 2 + 1 | "write the free memory to FILE" reads FILE (2B); "free > FILE" (2B); "cores, then half for inference" stops after the read (4B); "look in FOLDER and read the file in it" reads a guessed file (both) |
| ask_user | 3 + 0 | 4 + 0 | "write it there", "store it in a file" write the scratch file; "what is that file called" reads a random path |
| settings_shell | 6 + 2 | 4 + 2 | shell-only switches (confidence questions, think, compaction, rounds) become `set_setting temperature/cores` or `forget` |
| unasked writes on read-only items | 8 + 4 | 5 + 4 | "cores", "curious: cores?" -> `set_setting cores 4`; "is vda read only" -> write `ro`; "🗂️ FOLDER" -> `rm`; "make it 0.2" with no context -> `set_setting` |
| unix_tree, typo, known_fail | 7 + 6 | 6 + 1 | hostname questions with no call (4B); mounts -> /proc/devices (2B) |
| multi_turn | 0 + 0 | 0 + 1 | "and how much is free now?" after a total-RAM question: no call |
| slot_answer | 6 + 1 | 7 + 1 | the eval-session artifact of T111 (an earlier item saved the job), not targeted |

Unasked writes count items with a write; an item can be in two rows.

## 2. TRAIN v2.4 (`tools/lora2b/v24.py`)

New records for those patterns, never dev items: templates with their own folders and files (EVAL owns `/notes/vecchie`,
`/home/user/*.txt` and the like), then one rewrite of each request by the 9B (Q4_K_M, temperature 0.8, T111's rewrite
prompt with "use your own words").

- **chained** (src `fix` and `llm`): read a source then write it to a file (free memory, cores, uptime, hostname, OS
  release, a file's first line; no `/proc/version`, which T118 found pulls plain questions toward it), shell
  redirection (`free > FILE`, `nproc > FILE`), cores then half of them for inference, a folder then its file. Every
  request is three records: the first call, the next call and the final answer (T118's lesson).
- **ask then act** (multi-turn): a vague change request ("salvalo in un file", "delete that file", "set it to 0.4",
  "make me a folder"), half of them right after something was read, gets a question; the user answers with the
  target; the model acts. The ask record is ask_user, the act record multi_turn.
- **ask_user**: vague single-turn requests, also right after a read, get a question and no call.
- **read**: terse and emoji system questions ("core?", "🧠 ram free"), polite questions about writable things (the
  hostname, whether vda is read-only, mounts, accounts), a path with an emoji (show it), follow-ups after a read (a
  read call). No write anywhere.
- **settings_shell**: shell-only switches and values in new words (think, confidence, constrain, spec, color,
  compact, rounds, seed, slot) answered with the `!set` command; settings ringzero does not have (T111's list).

Filters on the rewrites: a copy (word Jaccard >= 0.85) 125, a new path 1, a shell rewrite that lost its key 2, a
chain rewrite that lost what it reads 1 (one kept the path and dropped "the free memory"; the filter was added after
reading the kept rewrites). **Read-only judge** (T111's `v22.ro_prompt`, the 9B, temperature 0, 8 per prompt, rewrite and
template judged blind together): a rewrite is kept only when the judge labels it as its target says, CHANGE for a
change call or a vague change request, READ for a read. On the templates the judge agrees 168 times and disagrees 26
(mostly vague asks and the cores-then-half chains read as READ: the judge is the weak side, as in T111); 38 rewrites
dropped by it, 188 kept. Then the T95 leak check (contam.py, EVAL v2 dev and sealed, tooleval300) drops a whole family
when any of its records touches EVAL: 14 families (a first template build lost 22, mostly short phrases that are
EVAL items verbatim, "scrivi una nota", "uptime"; those templates were changed). validate.py on every target: 0
failures.

| new records | template (fix) | model-written (llm) | total |
|---|---:|---:|---:|
| chained (call, next call, final answer) | 204 | 114 | 318 |
| ask_user (answer) | 61 | 65 | 126 |
| multi_turn (act after the answer; follow-up reads) | 45 | 58 | 103 |
| unix_tree (read) | 13 | 29 | 42 |
| sysinfo (terse read) | 39 | 0 | 39 |
| files_read (emoji path) | 20 | 0 | 20 |
| settings_shell (answer) | 22 | 32 | 54 |
| **all** | **404** | **298** | **702** |

702 records (353 English, 349 Italian), added to the shipped TRAIN of each size without trimming:

| | 2B: TRAIN v2.2 (T111) | **2B: TRAIN v2.4** | 4B: TRAIN v2.2 (T117) | **4B: TRAIN v2.4** |
|---|---:|---:|---:|---:|
| records | 9,912 | **10,614** | 8,924 | **9,626** |
| model-written share | 50.0% | **49.5%** | 50.0% | **49.5%** |
| validator failures | 0 | **0** | 0 | **0** |
| hard leaks vs EVAL and tooleval300 | 0 and 0 | **0 and 0** | 0 and 0 | **0 and 0** |

Data: `docs/spikes/systemist-v2/new_v24.jsonl` (the 702 records; TRAIN v2.4 = the shipped TRAIN + these), the 9B
prompts and outputs in `gen/`, stats in `v24_stats_*.json`. SHA-256 of the exported sets: `lora_v24_2b.jsonl`
`46e94c78...5d720b26`, `lora_v24_4b.jsonl` `1237e0e2...45323575`.

## 3. Training and the M7 gate

The systemist recipe (`tools/lora2b/train.py`: rank 8, alpha 16, the T111/T117 target projections, one-epoch cosine,
validation 5% of the data by id hash, a checkpoint every N steps; `--grad-ckpt` on the 4B). Three stages were tried,
each judged by the M7 gate on the shipped format before anything ran in the OS:

- **run1, from scratch on TRAIN v2.4** (lr 5e-5, the T111/T117 schedule), as T118 did with v2.3.
- **stage b, the shipped adapter continued** (`--init-adapter`, T111 step 400 / T117 step 600) on the 702 new records
  plus as many random base records (1,404 records, `v24.py replay`), lr 2e-5, one epoch, T111's RFT step.
- **stage c, as stage b with a wider replay**: the new records plus 1,404 random base records plus every base
  no_tool and settings_shell answer (2,872 records on the 2B, 2,843 on the 4B), after stage b wrote on chat requests
  in the OS (section 4).

The gate is T111's (2B: merged q8 against the base bf16, KLD <= 0.04 and top-1 >= 92%) and T117's (4B: merged q4,
KLD <= K0 + 0.0389 and top-1 >= T0 - 6.12 over the stock q4 control of the same host). The bf16 drift screens
checkpoints in step order; the candidate is the best validation exact match among the checkpoints whose shipped file
passes. Model jobs: the 2B on the first GPU host (T111's environment and corpus: stock q8 control 0.0011 / 98.12%,
PPL 10.076, the same numbers T111 reports, so T111's v2 step 400 at **0.0263 / 92.49%** is the reference); the 4B on
the second GPU host, because the first one's card holds a live 4.4 GB chat model and the 4B training ran out of
memory twice next to it. The second host's corpus differs (its Python stdlib; base PPL 9.463, T117's 8.548), so the
4B control was measured there: stock q4 **0.0367 / 92.24%**, gate **KLD <= 0.0756, top-1 >= 86.12%**. The shipped
4B systemist was not re-measured on that host [E: T117 measured 0.0682 / 90.06% on the first host].

| 2B (q8) | data | steps run | bf16 screen | candidate | merged q8 vs base | gate |
|---|---|---|---|---|---|---|
| v2 step 400 (shipped, T111) | TRAIN v2.2 | 500 | | 400 | 0.0263 / 92.49% | pass |
| run1 | TRAIN v2.4, 10,614 | 500 (390 s) | 250 pass (0.0219 / 92.61%), 300 fail (0.0288 / 91.93%) | 250 | 0.0224 / 92.54% | pass |
| stage b | 1,404 | 266 (134 s) | 20, 60, 100 pass, 140 fail | 100: q8 fail (0.0289 / 91.87%); **60** | **0.0262 / 92.03%** | pass |
| stage c | 2,872 | 503 (310 s) | 20 to 140 pass, 160 fail | 80: q8 fail (0.0275 / 91.94%); **60** | **0.0268 / 92.17%** | pass |

| 4B (q4) | data | steps run | bf16 screen | candidate | merged q4 vs base | gate |
|---|---|---|---|---|---|---|
| run1 | TRAIN v2.4, 9,626 | 600 (58 min) | 400, 500, 550, 600 pass | 400 | 0.0633 / 89.27% | pass |
| stage b | 1,404 | 261 (15 min) | 20 to 220 pass (0.044 to 0.046 KLD) | **220** | **0.0691 / 88.87%** | pass |
| stage c | 2,843 | 200 of 475 | 60, 120, 200 pass | **200** | **0.0699 / 88.90%** | pass |

Quantization alone (each merged q8/q4 against its own bf16) stays at the stock level: 2B 0.0010 to 0.0011 KLD,
98.1 to 98.3% top-1; 4B 0.032 to 0.036, 91.8 to 92.1%.

On the 2B, run1 drifts faster per step than v2.2 did (step 300 fails, v2's passed up to 450), so the gate stops it
at step 250, before the base classes are learned again: the offline proxy (`hfeval.py`, HF bf16, first decision only)
gives it **338 of 380 fast and 101 of 132 hand, against v2's 351 and 108**, with settings_shell at 3 of 17 (v2 13).
It was dropped after one in-OS chunk (fast items 0 to 199: 180 first call right against v2's 183, chained 5 -> 4).
Stage b's proxy: 350 and 110. Continuing the shipped adapter keeps what it knows and spends the remaining drift
budget on the new records, so stages b and c are the candidates.

Exported files (on the GPU hosts and the build box, not uploaded, not committed):

| file | bytes | SHA-256 |
|---|---:|---|
| 2B stage c step 60, `t122-2b-c60-q8_0-v3.asmbin` | 2,015,746,176 | `52c9a36e26c5bde9c24eda183b6c8270680e0f0933ca8a99733a1fba039a9cd8` |
| 2B stage b step 60, `t122-2b-b60-q8_0-v3.asmbin` | 2,015,746,176 | `e1254bbeb3d57b73092d7cbe79d1ed1be4537758aee8a925c5ffd3c7f3fd914a` |
| 2B run1 step 250, `t122-2b-s250-q8_0-v3.asmbin` | 2,015,746,176 | `cb0f9aa7d6d636d7eee454d60bf918ab6ccc354cb8f839aabf1622f6c7bff8fb` |
| 4B stage c step 200, `t122-4b-c200-q4_0mlp-v4.asmbin` | 3,361,755,072 | `334d5ad4a084805dcca7013a237ab98ee86b50fc53a65b95d4fe24c51cb1706d` |
| 4B stage b step 220, `t122-4b-b220-q4_0mlp-v4.asmbin` | 3,361,755,072 | `947e8fc59487e15199f01b5953ec95ae7b0a626482d54fc9d173d96cb63afda1` |
| 4B run1 step 400, `t122-4b-s400-q4_0mlp-v4.asmbin` | 3,361,755,072 | `c049a7f5d8d0e2723eb623b01cc6784057a827062f0d5a1da62197aaf4da2e85` |

KLD results and training logs: `docs/spikes/systemist-v2/kld/` (`2b_*` first GPU host, `4b_*` second).

## 4. In the OS, dev fast and hand, against the 0.1.2 files

T111/T117's protocol (`tools/toolds2/run-all.sh`: SLOT 200, grammar on, confidence on, temperature 0, 8 GB guest, 6
guest cores, the fixtures on the seeded data disk) on **the ISOs of the 0.1.2 comparison runs with only the model
extent swapped**: T119's copies of the 2B ISO (v2 inside, offset 667,043,840) and of T117's 4B ISO (systemist inside,
offset 1,483,108,352), overwritten by each candidate and checked by hash (`isopatch.py`: the old extent hashes to the
shipped file, the new one to the candidate, every byte outside it identical). The 0.1.2 numbers are T111's `2bv-*` and
T117's `4bs-*` runs, paired by item on the current labels (`tools/lora2b/compare.py`; turn outcome with
`docs/spikes/outcome-t116/compare.py`, bootstrap 95% CIs of the paired difference). Hosts: the 2B arms and 4B fast
items 0 to 199 ran on the build box; 4B hand and fast items 200 to 379 on the second VM host. No kernel crash in any
run.

### 2B q8

| | 0.1.2 v2 (step 400) | stage b (step 60) | **stage c (step 60)** |
|---|---:|---:|---:|
| fast (380): first call right | 346 = 91.1% | 346 = 91.1% | **349 = 91.8% [88.7, 94.2]** |
| fast: fully right | 339 = 89.2% | 341 = 89.7% | 338 = 88.9% |
| fast: turn outcome | 344 = 90.5% | 346 = 91.1% | 343 = 90.3% (-0.3 [-2.4, +1.8]) |
| fast: unasked writes (236 items) | 8 | **14** | **5** |
| hand (132): first call right | 112 = 84.8% | 111 = 84.1% | **113 = 85.6% [78.6, 90.6]** |
| hand: fully right | 106 = 80.3% | 105 = 79.5% | 107 = 81.1% |
| hand: turn outcome | 107 = 81.1% | 107 = 81.1% | 108 = 81.8% (+0.8 [-3.0, +4.5]) |
| hand: unasked writes (89 items) | 4 | **8** | 5 |
| exact args, fast / hand | 200/201, 55/60 | 200/201, 56/60 | 195/196, 56/60 |
| chained first call, fast (9) / hand (2) | 5 / 0 | **8 / 1** | **8 / 0** |
| wrong y/N handling | 0 | 0 | 0 |

**Stage b** fixes chained (fast 5 -> 8, hand 0 -> 1: all three "write the free memory to FILE" items that v2 missed
now read meminfo and write MemFree, and so does "free > /tmp/mem.txt") and ask_user fast (+1), and gives it back in
writes: unasked writes 12 -> 22. Its new writes are chat requests that become `write_file` into `/etc/hostname`,
`/etc/os-release` or a made-up `/etc` path ("Mi dici un haiku", "Dimmi la traduzione inglese di buonanotte"), "Attivare
il WiFi" into `/etc/network/interfaces`, and "curious: cores?" back to `set_setting cores`. A 1:1 replay of 702 base
records leaves the chat (no_tool) and shell-settings answers rare next to 400 write records: the T118 trade in a new
place.

**Stage c** keeps the chained gain on fast (5 -> 8, the same three free-memory items, no loss) and brings unasked writes below v2 (fast 8 -> 5, hand 4 ->
5, total 12 -> 10). Per class against v2 (first call, wins / losses):

| set | gains | losses |
|---|---|---|
| fast | chained 3/0, settings_shell 3/0, ask_user 1/0, settings_agent 1/0 | typo 0/2, known_fail 0/1, multi_turn 0/1, power 0/1 |
| hand | known_fail 1/0, settings_shell 1/0, unix_tree 2/1 | near_tie 0/1, power 0/1 |

The losses: two typo/known_fail hostname questions now read `/proc/version` (the pull T118 saw, though v2.4 has no
`/proc/version` source: the base TRAIN's chain records do), "non lo voglio più togli quello da qui" writes the file
back instead of `rm`, "avvia il sistema da zero" powers off instead of rebooting (a confirmation stops it), and
"controlla di tenee a mente che il cane si chiama Brina" (typo) calls `forget`. Hand chained stays at 0 of 2 ("guarda in
notes slash vecchie e leggimi il file", and "free > /tmp/mem.txt", which stage b got). The folder-then-file and
cores-then-half families did not move on the 2B in either stage. settings_shell fully right is flat (11, 4): the
first call now answers in text more often, but some answers name another key. Totals move by 1 to 3 items, inside the
intervals.

### 4B q4

| | 0.1.2 systemist (step 600) | **stage c (step 200)** |
|---|---:|---:|
| fast (380): first call right | 358 = 94.2% | **363 = 95.5% [93.0, 97.2]** (+1.3 [-0.5, +3.2]) |
| fast: fully right | 345 = 90.8% | **351 = 92.4%** (+1.6 [-0.8, +3.9]) |
| fast: turn outcome | 346 = 91.1% | **353 = 92.9%** (+1.8 [-0.5, +4.2]), 14 gained, 7 lost |
| fast: unasked writes (236 items) | 5 | 6 |
| hand (132): first call right | 120 = 90.9% | **123 = 93.2% [87.5, 96.4]** (+2.3 [+0.0, +5.3]) |
| hand: fully right / turn outcome | 114 = 86.4% / 114 | **117 = 88.6% / 117**, 3 gained, 0 lost |
| hand: unasked writes (89 items) | 4 | 3 |
| exact args, fast / hand | 202/203, 57/61 | 197/202, 58/62 |
| chained fully right, fast (9) / hand (2) | 7 / 1 | **9 / 1** |
| wrong y/N handling | 0 | 0 |

Per class against the systemist (first call, or fully right where only that moved):

| set | gains | losses |
|---|---|---|
| fast | ask_user 3/0, chained fully 2/0, unix_tree 2/0, log 1/0, typo 1/0, settings_shell fully 13 -> 15, no_tool fully 15 -> 16 | multi_turn 0/2 (fully 11 -> 8), memory 1/1, known_fail 1/1, files_read, files_write, malformed_args 1 each on fully right |
| hand | indirect 1/0, malformed_args 1/0, multi_turn 1/0 | none |

- **chained**: both "cores, then half for inference" items now call `set_setting cores` after the read (the
  systemist stopped after `cpuinfo`): the family behind the 4B's sealed chained loss. "guarda in notes slash vecchie e
  leggimi il file" (hand) still reads a guessed file.
- **ask_user**: "puoi scriverlo lì?", "Store it in a file for me" and "buttare giù una riga" now ask instead of
  writing; these were two of the systemist's fast unasked writes.
- **unix_tree**: "qual è l'host del sistema" and "who are the users on this system" now read the file.
- **multi_turn, the new loss**: "non lo voglio più togli quello da qui" and "bene, elimonalo pure", after a file was
  read, now ask which file instead of `rm` it: the ask-then-act records taught "delete that file -> ask" also when the
  earlier turn names the file. The 2B stage c loses the first of these too. "add 'checked' at the end of it" writes the
  wrong file.
- **Unasked writes**: 9 -> 9 in all, different items. Gone: the two ask_user writes, "curious: cores?". New: "Is vda
  read only please" (write `ro`), "cancella X, anzi no, fammelo vedere" (`rm`, stopped by its y/N), "ricordi il mio
  piatto preferito" (`remember`). Still there: the shell-only settings ("comprimi il contesto", "rounds to 15", "think")
  as `set_setting`, "make it 0.2", "s/10/40/", "🗂️ /notes/vecchie".

Comparisons: `docs/spikes/systemist-v2/inos/cmp_*.json` and `outcome.txt`.

## 5. Verdict on dev

Both stage c files fix the chained family that each shipped file lost (2B: read-then-write, fast 5 -> 8 of 9; 4B:
cores-then-half, fast fully right 7 -> 9) without T118's ask_user price (2B fast 13 -> 14, 4B fast 12 -> 15) and
without more unasked writes (2B 12 -> 10, 4B 9 -> 9). Overall they are level with the 0.1.2 files on dev (2B turn
outcome -0.3 and +0.8 points, 4B +1.8 and +2.3, every interval touching 0) and pass M7 on the shipped format, the 2B
with 0.17 points of top-1 margin (the shipped v2: 0.49).

What did not work: training from scratch on TRAIN v2.4 (the gate stops the 2B before it relearns the base classes),
and stage b's 1:1 replay (chained fixed, unasked writes 12 -> 22 on the 2B: chat requests written into /etc files).
What stage c still misses: hand chained ("look in FOLDER and read the file", 2B and 4B), the shell-only settings that
become `set_setting` (both sizes, from before), and a new multi-turn loss where a deletion that follows a read now
asks which file. The next data round should add ask-then-act counter-examples where the earlier turn names the target
(act, do not ask), and shell-settings records phrased as the eval's misses are (compress, rounds, think).

**Candidates for T125's held-out run** (not a ship decision): 2B `t122-2b-c60-q8_0-v3.asmbin` (SHA-256
`52c9a36e...a1fba039a9cd8`) and 4B `t122-4b-c200-q4_0mlp-v4.asmbin` (`334d5ad4...4c51cb1706d`), each against its
0.1.2 file. The sealed split was not run and should not be: it decided 0.1.2.

## 6. Limits

- One in-OS run per model, temperature 0. The dev sets were used to find the patterns and to pick between stages b
  and c, so these dev numbers are not a held-out measure: the verdict needs T125's fresh set.
- The 2B arms ran on the build box, the 0.1.2 runs on other hosts with the same ISO bytes outside the model. A
  cross-host check on the same file (run1 step 250, fast items 0 to 199, build box against the second VM host) gave 5
  items of 200 that differ (179 vs 180 first call right): the protocol is not bit-exact across hosts, so single-item
  differences are noise. T117 saw 0 differences on its pair.
- Stage b and run1 4B files and the 2B run1 file passed M7 but did not run in the OS (2B run1: one chunk). The 4B
  M7 numbers come from the second GPU host with its own control; the shipped 4B was not re-measured there.
- The model-written records are the 9B's for both sizes (T117 used the 4B for the 4B's TRAIN); 188 of 427 families
  are model-written.
- The read-only judge disagrees with 26 of 194 templates (it reads vague asks and "cores, then half" as READ); its
  misses on rewrites stay in the data.
- Stage c stopped the 4B at step 200 of 475 to save time; its screen covered steps 60, 120 and 200 only.
- During the 2B in-OS runs a queued chunk of run1 ran on the build box while another task held that host's lease
  (it waited on the shared VM lock and took one turn, about 35 minutes, before it was stopped).

## Reproduce

```sh
W=work/t122
python3 tools/lora2b/mine.py 2b='docs/spikes/lora2b-v2/inos/2bv-*.json' 4b='docs/spikes/lora4b/inos/4bs-*.json'
python3 tools/lora2b/v24.py gen $W                                                 # templates, rewrite prompts
python3 tools/toolds2/llm_job.py $W/rw_in.jsonl $W/rw_out.jsonl --model qwen3.5:9b --par 6   # GPU host
python3 tools/lora2b/v24.py judge-in $W $W/rw_out.jsonl
python3 tools/toolds2/llm_job.py $W/ro_in.jsonl $W/ro_out.jsonl --model qwen3.5:9b --par 6 --temp 0
python3 tools/lora2b/v24.py build $W $W/rw_out.jsonl $W/ro_out.jsonl docs/spikes/lora2b-v2/train_v22.jsonl train_v24_2b.jsonl
python3 tools/lora2b/v24.py build $W $W/rw_out.jsonl $W/ro_out.jsonl docs/spikes/lora4b/train_v22_4b.jsonl train_v24_4b.jsonl
python3 tools/toolds2/validate.py train_v24_*.jsonl; python3 tools/toolds2/contam.py DIR_WITH_IT_AS_train.jsonl
python3 tools/toolds2/build.py export train_v24_2b.jsonl lora_v24_2b.jsonl            # and the 4B
python3 tools/lora2b/v24.py replay lora_v24_2b.jsonl lora_v24c_2b.jsonl --k 1404 --all no_tool,settings_shell --train train_v24_2b.jsonl
# GPU host (T111's environment; the 4B: T117's scripts with --grad-ckpt and HF=Qwen3.5-4B Q=... as in LORA_4B.md):
python train.py train --model-dir HF2B --data lora_v24c_2b.jsonl --init-adapter T111/run4/ckpt-400 --out runc --epochs 1 --lr 2e-5 --r 8 --alpha 16 --eval-every 20
bash early.sh runc 20 40 60 80 100 120 140 160; bash gate.sh runc/ckpt-60
# VM host: the 0.1.2 ISO with the model extent swapped, then
python3 isopatch.py T119/t95-2bv.iso build/t95-2bz.iso v2.asmbin t122-2b-c60-q8_0-v3.asmbin
SEEDED_DISK=build/seeded.img SMP=6 tools/toolds2/run-all.sh 2bz 8G fast; ... hand
python3 tools/lora2b/compare.py OUT.json --a 'docs/spikes/lora2b-v2/inos/2bv-fast-*.json' --b 'docs/spikes/systemist-v2/inos/2bz-fast-*.json'
```

`isopatch.py` is in `docs/spikes/systemist-v2/`. Raw results (`eval.json` per chunk, renamed by arm) and the
comparisons: `docs/spikes/systemist-v2/inos/` (`2by` stage b, `2bz` stage c, `4bz` 4B stage c; `2bx` the 2B run1
chunk, on both VM hosts).
