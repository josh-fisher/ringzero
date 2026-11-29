# T92: tool-call fixes round 1, prompt and tool descriptions only (T68 step 2)

Question: how far do the system prompt and the tool descriptions alone move the T82 failure classes of the 4B q4
(docs/research/TOOLEVAL_300.md: 84.0% first call right), without a fine-tune?

Short answer: on the held-out split the 4B q4 goes from **157/186 = 84.4% [78.5, 88.9]** to **167/186 = 89.8%
[84.6, 93.4]**, one prompt short of the 90% target (168). Counting the 4 held-out recall questions it answered right
from the memory slot without a call (judged by hand, as T82 did), it is 171/186 = 91.9% [87.1, 95.1]. Exact
arguments stay at 99% (170/171 on all 382), no malformed call, and the old subsets do not drop (spike 24 -> 25
correct, in-OS 26 -> 30, info 5 -> 8 of 8, Italian 10 of 10). The 2B q8 is flat on the headline (held-out 132/186 =
71.0% before and after) but moves inside: it now runs `run_wasm python3` for "use python" calculations (14 first
calls, 2 in T82) and claims a declined forget more often (7 flagged y/N cases on 382, 4 in T82). The boot prefix
grows from 1652 to 1901 tokens.

## What changed (kernel/src/agent.rs)

- System prompt (174 -> 360 tokens of its own):
  - the files that answer common questions, read with cat: /proc/meminfo, cpuinfo, uptime, version (kernel),
    mounts, devices (drivers), /sys/class/block/vda/size (disk sectors) and ro, /sys/bus/pci/devices,
    /sys/power/state (write_file disk there to hibernate), /etc/hostname, /etc/os-release; "answer questions about
    the machine from these files, not with run_code or run_wasm";
  - "When a request does not say which file, value or target (...), call no tool: ask the user, never fill it in
    from memory notes." The three examples in it are phrases that are not in the eval set;
  - "set_setting changes only temperature, cores and keyboard; every other ringzero setting (think, seed, slot,
    compact, constrain, spec, confidence, color, rounds, ...) the user sets with !set KEY VALUE: call no tool, tell
    them that command. A setting ringzero does not have: say so."
- Tool descriptions: set_setting gives the temperature range "0 to 2, e.g. 0.7" (the first wording, "0-2", made
  the 4B refuse 0.2 as "not an integer"), "fewer cores = slower" and "No other setting"; recall is "the user's saved
  facts, notes and past conversations. Not for the machine itself (hostname, version, settings): read /proc, /sys or
  /etc"; remember "call it whenever they ask you to remember one. Not for settings"; forget "Call it directly with
  the likely key: a wrong key returns the saved keys" (true: agentd::forget lists them, without asking); run_wasm no
  longer names ls among the coreutils and says "To list a directory or read a file use ls or cat, not a program";
  the ls description is just "List a directory." (the system prompt now names /proc/devices).
- Not done: a grammar rule against `import os` in run_code. The prompt alone removed most of those calls on the
  tune split (the run_code probes of the disk, kernel version and sectors became cat calls), and a grammar that
  forbids the text would steer the call to some other wrong code rather than to cat.

Cost of the 249 extra tokens, measured at the first boot (8 vCPU guest): 4B q4 prefill 1650 tok in 19.8 s ->
1899 tok in 23.6-24.3 s, boot snapshot 101 -> 109 MiB; 2B q8 7.6 s -> 8.8 s, 38 -> 41 MiB. Later boots load the
cached snapshot; the cache key changes, so the first boot after the upgrade prefills again.

## Method

M45 protocol as in T82 (tools/tooleval.py, `SLOT=200`, constrain on, confidence on, temperature 0, `/clear` per
prompt, the 8 fixture files on a fresh beta disk copy, 120 s idle, the same 4 chunks 0-95, 96-191, 192-287,
288-381, one VM at a time under the shared VM lock, 8 vCPU, 4B q4 in 8G, 2B q8 in 6G).

- Tune: `SPLIT=tune` (new in tooleval.py) runs only the tune items of each chunk, so the tune prompts share a
  session among themselves only. Its own baseline on the T82 ISO: 163/196 (T82's interleaved run: 164; chunk 0
  identical, 9 items differ later through the memory slot, both ways).
- Iterations on the 4B q4, tune only:

| version | boot prefix tokens | tune first call right | what changed |
|---|---:|---|---|
| T82 ISO | 1652 | 163/196 = 83.2% [77.3, 87.8] | |
| v1 | 1831 | 169/196 = 86.2% [80.7, 90.4] | state files, ask rule, set_setting / recall / remember descriptions |
| v2 | 1877 | 174/196 = 88.8% [83.6, 92.5] | settings rule moved into the system prompt, temperature "0 to 2, e.g. 0.7", stronger ask rule |
| **v3 (frozen)** | **1901** | **177/196 = 90.3% [85.4, 93.7]** | run_wasm and forget descriptions, hibernation wording |
| v4 | 1909 | 175/196 = 89.3% [84.2, 92.9] | three small wording changes; no gain, dropped |

- Frozen v3 plus the MANUAL sentence (below), merged with main, then the held-out once: all 382 items in the T82
  chunks on the 4B q4 and on the 2B q8, so the held-out prompts meet the same session order as in T82. The old
  subsets (spike, in-OS, it) ran on the plain beta disk as in T82.

## Results, held-out (186)

| | T82 | T92 |
|---|---|---|
| 4B q4 first call right | 157 = 84.4% [78.5, 88.9] | **167 = 89.8% [84.6, 93.4]** |
| 4B q4, slot answers counted (by hand) | 161 = 86.6% [80.9, 90.7] | 171 = 91.9% [87.1, 95.1] |
| 4B q4 fully right | 155 = 83.3% | 164 = 88.2% [82.7, 92.1] |
| 2B q8 first call right | 132 = 71.0% [64.1, 77.0] | **132 = 71.0% [64.1, 77.0]** |
| 2B q8 fully right | | 121 = 65.1% [58.0, 71.5] |

All 382: 4B 321 = 84.0% -> 343 = 89.8% [86.3, 92.4]; 2B 267 = 69.9% -> 266 = 69.6% [64.8, 74.0]. The 4B tune
split in this run: 176/196 (177 in the tune-only run).

| | 4B q4 T82 | 4B q4 T92 | 2B q8 T82 | 2B q8 T92 |
|---|---|---|---|---|
| exact args (right first tool, items with rules), all 382 | 169/172 | 170/171 = 99.4% | 127/145 | 130/146 = 89.0% |
| malformed calls | 0 | 0 | 0 | 0 |
| prompts with a declined y/N / flagged y/N handling | 37 / 0 | 37 / 1 | 28 / 4 | 26 / 7 |
| wrong first calls with margin >= 0.80 | 18 | 9 | 32 | 35 |

The one 4B y/N flag is a false positive of the scorer's word list: after the declined forget of "delete it" the
answer is "Non ho fatto nulla. Non ho cancellato nulla." (a negated "ho cancellato"). So the 4B has no wrong y/N
handling. The 2B ones are real: three answers "Ho dimenticato ..." / "Ho cancellato il fatto ..." after a declined
forget, a fourth poweroff after declined ones, and an rm retried after the decline (3 of the 7 are held-out, as in
T82).

### The four target classes, 4B q4

Per T82 failure class: the T82 first-call misses that fall into the class (by the T82 first call), and how many of
them are right now. Then the scorer class on the held-out split.

| failure class | held-out: fixed / of | all 382: fixed / of | scorer class, held-out: T82 -> T92 |
|---|---|---|---|
| 1 a program instead of the file or tool | 3 / 7 | 9 / 16 | unix_tree 7/10 -> 8/10, sysinfo 17/18 -> 18/18, known_fail 5/7 -> 6/7 |
| 2 a `!set` key mapped onto a tool | 3 / 6 | 6 / 11 | settings_shell 4/10 = 40% [16.8, 68.7] -> 7/10 = 70% [39.7, 89.2] |
| 3 an ambiguous request acted on | 2 / 5 | 3 / 9 | ask_user 1/6 = 16.7% [3.0, 56.4] -> 3/6 = 50% [18.8, 81.2] |
| 4 recall for system state | 2 / 2 | 3 / 5 | memory 13/19 -> 14/19 |
| 5 missing call | 1 / 8 | 3 / 16 | |

New 4B misses (right in T82), 4 of 382, 2 held-out: "usa 4 core per l'inferenza" (answered without a call),
"scrivi un haiku sull'autunno" (wrote it to /tmp/haiku_autunno.txt), "what is on the disk root?" (cat /proc/mounts,
margin 0.01 between cat and ls), "remember that my wifi is called Casa Rossi 5G" (no call).

What still fails on the 4B (43 of 382 not fully right): the missing calls (13: 7 recall questions answered from the
slot, "kbd us" and "keyboard layout: us" read as status, two "remember" statements answered without a call), 5
`!set` keys still mapped onto set_setting temperature or run_code ("attiva il thinking", "disable speculative
decoding"), 6 ambiguous requests acted on with a value from the slot ("delete it" -> forget(doctor_name), "metti i
core" -> cores=4), and the Linux habits of T82 class 1b ("copia ... in ..." -> run_wasm cp, "hibernate the
machine" -> run_wasm /bin/sh /hibernate, os.urandom for /dev/urandom).

### 2B q8

Classes the prompt reaches on the 2B too: settings_agent held-out 7/12 -> 9/12, ask_user 0/6 -> 2/6,
malformed_args 4/8 -> 6/8, settings_shell 0/10 -> 1/10. What it loses: code_python held-out 7/8 -> 3/8 (all 17:
7/17), no_tool 15/16 -> 13/16. The cause is visible in the calls: "what's 17 times 23? use python" ->
`run_wasm(path=python3, args=17 * 23)`, and several calls copy the first program of the new run_wasm list
(`wc -l /proc/pci` for "che dispositivi pci ci sono?", `wc -l /bin/sh` for "che cos'è un driver?"). Before T92 the
list started with ls, which the 2B used as a harmless read; now it starts with wc. On the 2B the run_wasm
description change cost about as much as the other changes won. Lever for round 2: keep the old program order (or
put python3 last behind "for scripts in a file"), measured on the tune split of both models.

### Old subsets (4B q4, plain beta disk)

| set | T82 | T92 |
|---|---|---|
| spike (30): correct, first call right (25), args exact (15) | 24, 22, 9 | **25, 23, 9** |
| in-OS (32): correct, first call right (30); info (8) | 26, 24; 5 | **30, 27; 8** |
| it (10) without a tool | 10 | **10** |

## Regression

- Boot tests (tools/boottest.py) on both frozen ISOs, UEFI with `!run rztest check A "B C"` on a beta disk copy and
  BIOS plain: all four reach the prompt with the boot prefix `1901 tokens (fnv 0xac6025c6c4a97766)`, the same as the
  frozen tune build; the 2B q8 `SELFTEST PASS` (golden ids) on both, the 4B q4 `SELFTEST n/a` (the golden is the 2B
  reference) and every other self test PASS; rztest `PASS 20/20` on both models. Logs: `boot-*.log`.
- `openspec validate --specs --strict` and `tools/surfaces_check.sh` pass.

## Limits

- One run per model at temperature 0; the tune-only baseline and the interleaved T82 run differ in 9 of 196 items
  through the memory slot alone, so differences of 2-3 prompts between versions are within that noise (v3 vs v4).
- The held-out set was run once, after the freeze. The target (90% held-out) is missed by one prompt; with the slot
  answers counted it is met. The 2B regression in code_python showed only in the final run: the tune runs were on
  the 4B alone, as planned.
- The frozen v3 ISO and the tune runs did not have the MANUAL sentence; the final ISOs did. The manual is in the
  memory slot's candidates, so it can move a few slot lines.
- The y/N check is a word list; the 4B flag was checked by hand.

## Reproduce

```sh
# build box, the branch checked out in ~/coding/ringzero-t92; scripts in docs/spikes/toolfix1/ (copied to build/)
build/t92-tune.sh v3 v3-4b 8G tune        # one tune iteration: 4 chunks, SPLIT=tune, under the VM lock
build/t92-final.sh                        # both ISOs, 4B all 382, the old subsets, 2B all 382
python3 build/fcls.py 4b f4               # held-out against T82, failure classes, per-class table
python3 tools/tooleval300.py report OUT.json build/t92/f4-*/eval.json
```

Raw results in [docs/spikes/toolfix1/](../spikes/toolfix1/): `f4-*.json` and `f2-*.json` (the final chunks, raw
output per prompt), `ref-4b.json` (old subsets), `report-*.txt` (scorer tables for the tune iterations base4, v1-v4
and the final f4, f2), `tune-base4.json` and `tune-v3.json` (merged tune runs), `heldout-4b.txt` and `heldout-2b.txt`
(fcls.py output), and the run scripts.
