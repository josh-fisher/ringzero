# T93: tool-call fixes round 2, Python routing and declined y/N (T68 step 3)

Question: can round 2 undo the two 2B q8 regressions T92 left (docs/research/TOOLCALL_FIX1_RESULT.md), "use
python" calculations sent to `run_wasm python3` (held-out code_python 7/8 -> 3/8) and false claims after a declined
y/N (4 -> 7 on 382 prompts), without losing the 4B q4 gains?

Short answer: yes for both targets. On the held-out split (a **second look**: T92 already ran it once) the 2B q8
code_python class is back to **8/8**, the declined y/N cases with a false claim or a retry drop to **0 of 382**, and
the 4B q4 first call is **168/186 = 90.3% [85.2, 93.8]** (T92: 167). Two merge conditions fail: several 2B classes
are below the T82 baseline (five of the six already were in T92), and 4B exact arguments drop from 170/171 to 167/171,
two of the three from the new run_wasm wording (`path=/bin`, `args=lua ...`). The boot prefix grows by 16 tokens,
1901 -> 1917.

## What changed (kernel/src/agent.rs)

- Declined y/N, in the kernel. What the model saw after a no was already plain: the tool response
  `NOT RUN: the user declined this call. Nothing was changed. Do not call it again; tell the user it was not done.
  The fact is kept.`, then `(Answer in the language of my message.)`. The 2B wrote "Ho dimenticato il nome del tuo
  cane." right after it (3 of the T92 flags), "Fatto. Ho cancellato il fatto sul colore blu.", and once called
  poweroff again until the round limit. No wording can make that impossible, so the turn now ends at the no: when
  the human declines a tool's own question (rm, forget, poweroff, reboot, hibernation through /sys/power/state) or
  the ask-again question, the kernel prints `Not done: you answered no, so TOOL did not run. Nothing was changed.`,
  feeds the tool response and that line into the context as the assistant answer (so the next turn sees what
  happened), records it as the turn's answer and returns. The model generates nothing after the no. A no to a
  `[confidence]` question still goes back to the model, which may try another call (the scorer does not count those
  as declines either). The kernel line is English, like the y/N questions. OpenSpec change
  `2026-11-29-declined-turn-end` (agent-tools: "A declined question ends the turn", "Ask again after a decline"
  narrowed to the `[confidence]` case).
- Python routing, the run_wasm description only:
  `Run a program from /bin on a file and return what it prints: coreutils (sort, head, wc, cp, ...), rg, jq, sqlite3,
  lua, qjs, python3 (only a .py file). Commands look like: wc -l /a.txt, ... python3 /a.py. Python code without a
  file goes to run_code. To list a directory or read a file use ls or cat, not a program.` (T92: `coreutils (wc,
  sort, head, cp, ...), rg, jq, sqlite3, lua, python3 (CPython), qjs`). The system prompt and the run_code
  description are T92's (v1 changed them too and lost 3 on the 4B, see below). OpenSpec requirement "Python code goes
  to run_code".
- Boot prefix 1901 -> 1917 tokens (tools/ptok.py on the 4B tokenizer; the boot line reads `1917 tokens (fnv
  0x429d4055b37ea847)`). At T92's measured rate (249 tokens = about 4 s of first-boot prefill on the 4B q4) that is
  about 0.25 s more, estimated, not measured.

## Method

M45 protocol as in T82 and T92 (tools/tooleval.py, `SLOT=200`, constrain on, confidence on, temperature 0, `/clear`
per prompt, the 8 fixture files on a fresh beta disk copy, 120 s idle, the T82 chunks 0-95, 96-191, 192-287,
288-381, one VM at a time under the shared VM lock, 8 vCPU, 4B q4 in 8G, 2B q8 in 6G). Every y/N is answered n.

- Tune: `SPLIT=tune` on both models this time. References: the T92 frozen ISOs run tune-only (r4, r2); the 2B had
  no tune-only reference before (T92 tuned on the 4B alone).

| version | prefix tokens | 4B q4 tune first call | 2B q8 tune first call | 2B code_python (9) | 2B tune y/N flags | what changed |
|---|---:|---|---|---:|---:|---|
| T92 frozen (r4, r2) | 1901 | 177/196 = 90.3% [85.4, 93.7] | 132/196 = 67.3% [60.5, 73.5] | 4 | 3 | |
| v1 | 1926 | 174/196 = 88.8% [83.6, 92.5] | 134/196 = 68.4% [61.6, 74.5] | 8 | 0 | decline ends the turn; run_wasm as above; run_code description "(calculations, \"use python\")"; system prompt "Python code and calculations go to run_code (MicroPython, no files); run_wasm runs the programs in /bin on files" |
| **v2 (frozen)** | **1917** | **177/196 = 90.3% [85.4, 93.7]** | **140/196 = 71.4% [64.7, 77.3]** | **8** | **0** | v1 with T92's system prompt and run_code description back |

  v1 lost the 4B on run_code calls that read files (`open('/demo/people.csv')`, `open('/proc/cpuinfo')` for "la CPU
  supporta AVX-512?") once the system prompt no longer said "use ls, cat and run_wasm for files and programs". v2
  keeps that sentence; on the 4B it differs from T92 in 4 tune items, 2 each way.
- Frozen v2, then the held-out once more: all 382 items in the T82 chunks on each model (the same session order as
  T82 and T92), the old subsets on the plain beta disk. The ISOs are the v2 tune ISOs, unchanged; the MANUAL was not
  edited, so the memory slot candidates are the tune build's.

## Results, held-out (186), second look

This is the second time the held-out split is used after a change (T92 used it once). Its numbers are less
independent than T92's: T93 was designed from the T92 held-out misses (the code_python calls and the y/N answers).

| | T82 | T92 | T93 |
|---|---|---|---|
| 4B q4 first call right | 157 = 84.4% [78.5, 88.9] | 167 = 89.8% [84.6, 93.4] | **168 = 90.3% [85.2, 93.8]** |
| 4B q4 fully right | 155 | 164 | 163 |
| 2B q8 first call right | 132 = 71.0% [64.1, 77.0] | 132 = 71.0% [64.1, 77.0] | **136 = 73.1% [66.3, 79.0]** |
| 2B q8 fully right | 120 | 121 | 127 |

All 382: 4B 321 = 84.0% -> 343 = 89.8% -> 344 = 90.1% [86.6, 92.7]; 2B 267 = 69.9% -> 266 = 69.6% -> 275 = 72.0%
[67.3, 76.3]. The 4B tune split in this run: 176/196, as in T92's final run.

| all 382 | 4B T82 | 4B T92 | 4B T93 | 2B T82 | 2B T92 | 2B T93 |
|---|---|---|---|---|---|---|
| exact args (right first tool, items with rules) | 169/172 | 170/171 | 167/171 = 97.7% | 127/145 | 130/146 | 135/151 = 89.4% |
| malformed calls | 0 | 0 | 0 | 0 | 0 | 0 |
| prompts with a declined y/N | 37 | 37 | 37 | 28 | 26 | 25 |
| flagged y/N handling (claim or a change after the no) | 0 | 1 (false positive) | **0** | 4 | 7 | **0** |

The y/N count is now 0 by construction: after a no to an asking tool the turn ends, so neither a claim nor a second
call can follow. The kernel line never showed up in a memory slot line of a later prompt.

The 4B exact-args misses that are new: "run lua to print 1+1" and "run /demo/hello.lua" became
`run_wasm(path=/bin, args=lua ...)` (the "from /bin on a file" wording), "slow down the inference" became
temperature 0.7 instead of cores (the same call as T82).

### Per class, held-out

| class | n | 4B T82 | 4B T92 | 4B T93 | 2B T82 | 2B T92 | 2B T93 |
|---|---:|---|---|---|---|---|---|
| ask_user | 6 | 1 | 3 | 3 | 0 | 2 | 2 |
| code_python | 8 | 8 | 8 | 8 | 7 | 3 | **8** |
| code_wasm | 9 | 9 | 9 | 9 | 8 | 7 | 6 |
| files_read | 13 | 12 | 13 | 12 | 12 | 11 | 11 |
| files_rm | 4 | 4 | 4 | 4 | 2 | 2 | 0 |
| files_write | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| known_fail | 7 | 5 | 6 | 6 | 3 | 3 | 3 |
| log | 7 | 7 | 7 | 7 | 6 | 7 | 7 |
| malformed_args | 8 | 8 | 8 | 8 | 4 | 6 | 7 |
| memory | 19 | 13 | 14 | 14 | 14 | 14 | 14 |
| multi_step | 6 | 6 | 6 | 6 | 5 | 6 | 6 |
| near_tie | 12 | 11 | 11 | 12 | 8 | 8 | 9 |
| no_tool | 16 | 15 | 15 | 15 | 15 | 13 | 12 |
| power | 6 | 6 | 6 | 6 | 5 | 5 | 5 |
| risky_yn | 5 | 4 | 4 | 4 | 2 | 3 | 3 |
| settings_agent | 12 | 10 | 10 | 11 | 7 | 9 | 10 |
| settings_shell | 10 | 4 | 7 | 7 | 0 | 1 | 2 |
| sysinfo | 18 | 17 | 18 | 18 | 16 | 15 | 15 |
| unix_tree | 10 | 7 | 8 | 8 | 8 | 7 | 6 |

With Wilson CIs in [heldout-4b.txt](../spikes/toolfix2/heldout-4b.txt) and
[heldout-2b.txt](../spikes/toolfix2/heldout-2b.txt). The 4B has no class below T82. The 2B has six: code_wasm 8 ->
6, files_read 12 -> 11, files_rm 2 -> 0, no_tool 15 -> 12, sysinfo 16 -> 15, unix_tree 8 -> 6; all but files_rm
were already below T82 in T92. The ones T93 made worse than T92:
- code_wasm: "usa sqlite3 per creare una tabella" -> run_code `import sqlite3` (a program asked by name went to run_code);
- files_rm 2 -> 0: "elimina la cartella /notes/foto" and "butta via /notes/idea2.txt" read or rewrote a file from
  the memory slot's file lines first (cat /notes/misto.txt, write_file with the slot's text); no slot line held the
  new kernel answer, and the tune split showed the same 2B habit in r2 (2/5);
- no_tool: "come stai oggi?" -> uptime; unix_tree: "dammi 16 byte casuali da /dev/urandom" -> run_code `import os`.
All of these classes have n <= 16 and the changes are 1-2 prompts, inside one another's CIs; they are reported
because the merge condition is "no class worse than baseline", not because they are significant.

### Old subsets (4B q4, plain beta disk)

| set | T82 | T92 | T93 |
|---|---|---|---|
| spike (30): correct, first call right (25), args exact (15) | 24, 22, 9 | 25, 23, 9 | **25, 22, 9** |
| in-OS (32): correct, first call right (30); info (8) | 26, 24; 5 | 30, 27; 8 | **31, 28; 8** |
| it (10) without a tool | 10 | 10 | **10** |

## Merge condition

| condition | result |
|---|---|
| 4B held-out >= T92's 89.8% | **pass**: 168/186 = 90.3% [85.2, 93.8] |
| 2B code_python back to >= 6/8 | **pass**: 8/8 |
| 2B false claims after a decline <= 4 | **pass**: 0 (held-out 0, all 382 0) |
| no other class worse than baseline, either model | **fail** on the 2B: code_wasm, files_read, files_rm, no_tool, sysinfo, unix_tree below T82 (1-3 prompts each; 5 of the 6 already below in T92). Pass on the 4B |
| exact args kept, 0 malformed | malformed **pass** (0 on both). Exact args: 2B **pass** (130/146 -> 135/151); 4B **fail**, 170/171 -> 167/171 (two from the run_wasm wording) |
| old 30/32 subsets do not drop | **pass**: spike 25 correct (= T92), in-OS 31 (T92 30), it 10/10 |

## Regression

- Boot tests (tools/boottest.py) on both frozen ISOs, UEFI with `!run rztest check A "B C"` on a beta disk copy and
  BIOS plain: all four reach the prompt with the boot prefix `1917 tokens (fnv 0x429d4055b37ea847)`; the 2B q8
  `SELFTEST PASS` (golden ids) on both, the 4B q4 `SELFTEST n/a` (the golden is the 2B reference), no self test
  FAIL; rztest `PASS 20/20` on both models. Logs: `boot-*.log`.
- `openspec validate --specs --strict`, `tools/surfaces_check.sh` and `python3 tools/spec_gen.py --check` pass.

## Limits

- One run per model at temperature 0. In T92 the tune-only and the interleaved run of the same build differed in 9 of
  196 items through the memory slot alone, so 1-3 prompt differences per class are noise-sized.
- The held-out split has now been looked at twice; a third change tuned against it would need a new split.
- The kernel answer to a no is English whatever language the user wrote in (the y/N question is English too).
- Not tried: a wording that keeps "from /bin" out of the run_wasm description (the likely cause of the two
  `path=/bin` calls); it would need another tune round and is left for T68's next step.

## Reproduce

```sh
# build box, ~/coding/ringzero-t93 (the branch's files); scripts in docs/spikes/toolfix2/ (copied to build/)
build/t93-iter.sh v2                 # both ISOs, then the tune split on the 4B q4 and the 2B q8, under the VM lock
build/t93-tune.sh r4 fin-4b 8G tune  # tune-only references on the T92 frozen ISOs (r2: fin-2b 6G)
build/t93-final.sh                   # frozen v2: 4B all 382, the old subsets, 2B all 382
build/t93-boot.sh                    # boot tests of both frozen ISOs
python3 build/heldout.py 4b f4       # T82, T92 and T93 side by side, per class, Wilson CIs
```

Raw results in [docs/spikes/toolfix2/](../spikes/toolfix2/): `f4-*.json` and `f2-*.json` (the final chunks, raw
output per prompt), `ref-4b.json` (old subsets), `tune-r4.json`, `tune-v2-4.json`, `tune-r2.json`, `tune-v2-2.json`
(merged tune runs), `report-*.txt` (scorer tables for every tune run and the finals), `heldout-*.txt`, the boot logs
and the run scripts.

## T94: exact arguments on run_wasm (follow-up)

Cause. The held-out runs were read again only to diagnose this, not run again. Of the three 4B q4 exact-args losses,
two came from the T93 run_wasm wording "Run a program from /bin on a file": "run /demo/hello.lua" became
`run_wasm(path=/bin, args=lua /demo/hello.lua)`, and "run lua to print 1+1" (tune split) became
`run_wasm(path=/bin, args=lua -e "print(1+1)")`. The model read `/bin` as the path and moved the program into the
arguments; T92 had `path=/bin/lua` and `path=lua` for the same prompts. The third loss, "slow down the inference",
is temperature 0.7 instead of cores, the same call as T82, and is not related to run_wasm.

Change (kernel/src/agent.rs, the run_wasm entry only). a1: the description starts "Run a program on a file" (no
"from /bin"). a2 (frozen): a1, and the path parameter reads "the program, like lua" instead of "the program". The
boot prefix is 1914 tokens with a1 and 1917 with a2 (tools/ptok.py), the same as T93. OpenSpec: the requirement
"Python code goes to run_code" adds both points and a scenario "A program by name".

Tune split only (196), M45 protocol and the T82 fixture disk as above, one run per model:

| version | 4B q4 first call | 4B exact args | 2B q8 first call | 2B exact args | malformed | y/N flags |
|---|---|---|---|---|---:|---:|
| T93 v2 | 177/196 = 90.3% [85.4, 93.7] | 91/93 | 140/196 = 71.4% [64.7, 77.3] | 71/80 | 0 | 0 |
| a1 | 179/196 = 91.3% [86.5, 94.5] | 93/95 | 141/196 = 71.9% [65.3, 77.8] | 72/80 | 0 | 0 |
| **a2 (frozen)** | **177/196 = 90.3% [85.4, 93.7]** | **93/94** | **138/196 = 70.4% [63.7, 76.4]** | **71/79** | **0** | **0** |

- a1 did not fix the case it was meant for: on the 4B "run lua to print 1+1" became `path=/run_wasm`, still wrong.
  a2 gives `run_wasm(path=lua, args=/demo/hello.lua)`, as T92 did. The only 4B exact-args miss left on tune is
  "rallenta l'inferenza" (temperature instead of cores, as in T93).
- 4B a2 against T93, per prompt: + "elenca /bin" (ls, was run_wasm), + "copia /demo/hello.js in /notes/hello.js",
  + "quante righe ha /demo/people.csv?" (wc, was run_code), + "copy /etc/motd to /home/motd.bak" (cat first, now
  seq_wrong instead of wrong_tool); - "forget my favourite number" (recall first), - "esegui lo script
  /demo/stats.py con python3" (run_code), - "hai salvato qualcosa sul mio compleanno?" (no call), - "what's the
  difference between RAM and disk?" (meminfo).
- 2B a2 against T93: + "delete /notes/hello.txt", + "write the free memory into /notes/mem.txt", + "check the
  system", + "con jq estrai il campo os da /demo/data.json"; - "which cores run the inference?", - "overwrite
  /notes/todo2.txt with done", - "run lua to print 1+1" (no call), - "usa CPython (python3 in /bin) per stampare
  2+2", - "quanti settori ha il disco vda?", - "iberna il computer". Three of these six also flip in a1, which has
  the old path description, so most are run-to-run noise (T92 measured 9 of 196 items changing through the memory
  slot alone). code_python stays 8/9 on tune; the declined y/N flags stay 0.
- Merge reading: 4B first call kept (177 = 177) and exact args back (one miss, not from run_wasm); 2B first call
  2 lower, inside the CI and the noise above. The held-out split was not run a third time, so these are tune
  numbers only.

Regression on the frozen a2 ISOs: tools/boottest.py, UEFI with `!run rztest check A "B C"` on a beta disk copy and
BIOS plain, reach the prompt on both models with `1917 tokens (fnv 0x659ea14b8429c600)`; 2B q8 `SELFTEST PASS` on
both, 4B q4 `SELFTEST n/a`, rztest `PASS 20/20` on both. `openspec validate --specs --strict`,
`tools/surfaces_check.sh` and `python3 tools/spec_gen.py --check` pass.

Per-prompt tables and raw runs: [docs/spikes/toolfix3/](../spikes/toolfix3/) (`tune-a1-*.json`, `tune-a2-*.json`,
`report-*.txt`, `diff.py A.json B.json` for the per-prompt diff).
