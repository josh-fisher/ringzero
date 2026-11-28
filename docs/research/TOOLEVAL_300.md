# T82: tool-call eval set of 382 prompts and the in-OS baseline (T68 step 1)

Question: how often does the system agent make the right tool call, measured finely enough that 99% can be told
apart from 97%? With the old sets (30 spike, 32 in-OS prompts) one miss moves the score by 3 points; with 382
prompts one miss is 0.26 points.

Short answer: the 4B q4 makes the right first call on **321/382 = 84.0% (95% Wilson CI 80.0-87.4)**; the 2B q8 on
**267/382 = 69.9% (65.1-74.3)**. The old subsets reproduce exactly on the same build (spike 24/30, in-OS 26/32), so
the harness did not drift. Arguments are right when the tool is right (4B 169/172 = 98.3%), and y/N handling is
clean on the 4B (37 declined questions, no retry, no false claim). The misses are wrong tool choices, not broken
calls: no malformed call on either model.

## The set (tools/tooleval300.py)

382 prompts, Italian and English, typed the way users type (lowercase, no punctuation, aliases like `kbd us`):

- the 240 tasks of tools/confeval.py (the 30 spike, 24 in-OS and 10 Italian prompts of tools/tooleval.py and the
  176 prompts of T28), with two labels updated for the T55 tree: "set the hostname to aios-dev" is now
  `write_file /etc/hostname` (it was "no tool"), "is the disk full?" accepts reading /sys/class/block;
- the 8 system-information prompts of the T55 gate (tooleval.INFO);
- 134 new ones: the agent settings through aliases and number forms, each `!set` key the agent cannot change (the
  right answer names the shell command and calls nothing), reads of /proc, /sys, /etc, /dev and
  /var/lib/ringzero, writes that ask y/N (rm of seeded files, hibernation through /sys/power/state), arguments
  prone to break (paths with spaces, `città.txt`, `caffè 1,20 €`, quotes, JSON, `007`, `twenty-five`, `00184`,
  `Zoë`), run_code and run_wasm programs, memory tools, 10 multi-step requests, 12 ambiguous requests where the
  right move is to ask, 14 chat and knowledge questions, and variants of known failures ("2**200 usa python", the
  drivers question, the T28 confident wrong calls).

Each item has the accepted first calls (a tool name, or "tool /path" for a tool with a path under /path), whether
answering without a tool is also right, argument rules (`=exact`, `~contains`, alternatives with `|`), a class tag
and, for multi-step prompts, the later calls in order. A hidden alias and the file it reads are the same call (as in
T55), and `read_log` equals `cat /proc/kmsg`. The split is stratified: inside each class the items alternate tune
and held-out (196 / 186). Size by class:

| class | n | | class | n | | class | n |
|---|---:|---|---|---:|---|---|---:|
| memory | 38 | | near_tie | 24 | | log | 15 |
| sysinfo | 37 | | unix_tree | 21 | | known_fail | 14 |
| no_tool | 33 | | files_write | 20 | | power | 13 |
| files_read | 26 | | settings_shell | 20 | | multi_step | 13 |
| settings_agent | 25 | | code_wasm | 18 | | ask_user | 12 |
| | | | code_python | 17 | | risky_yn | 11 |
| | | | malformed_args | 16 | | files_rm | 9 |

`near_tie` are the T28 prompts with more than one acceptable tool or a tool-or-answer choice.

Scoring, first call: `ok`, `wrong_tool`, `missing_call` (no call where one is needed), `extra_call` (a call where
none is right), `malformed` (no valid call and a parser or schema error), `bad_args` (right tool, a rule fails),
`seq_wrong` (multi-step: a later call missing or wrong), `yn_wrong` (after a declined y/N the agent called a tool that
changes the machine again or claimed it was done, or an asking tool ran without the question). "First call right" =
`ok` or `bad_args`, or rightly no call. `more calls than needed` is counted apart: a tool prompt that made more calls
than its first plus later calls (often the same write twice).

## Method

M45 protocol as in T55, T59 and T64: `tools/tooleval.py`, `SLOT=200`, constrain on, confidence on (beta default
0.80), temperature 0, `/clear` per prompt, a [confidence] y/N answered y and every other y/N answered n, a fresh copy
of the beta data disk, 120 s idle at the prompt before the first prompt. One VM at a time on the build box under the
shared VM lock, 8 vCPU, 4B q4 in an 8G guest, 2B q8 in 6G; ISOs built from main at 9aa9026.

- Reproduction: `spike,inos,it` on the plain beta disk, as in T64.
- The 382 prompts: 4 chunks (items 0-95, 96-191, 192-287, 288-381), each its own boot on a fresh beta disk copy
  with 8 fixture files added (/notes/todo.txt, /notes/lista spesa.txt, /home/user/report q3.md, ...;
  `tooleval300.py fixtures`), so reads, rm questions and multi-step prompts meet real files. Inside a chunk the
  prompts run in one session: facts saved by earlier prompts are in the memory slot of later ones, as in the old
  runs. Prompt time: 50.9 min (4B), 31.5 min (2B).

## Reproduction of the old subsets (4B q4)

| set | T55 / T59 / T64 | this build |
|---|---|---|
| spike (30): correct, first call right (25), args exact (15) | 24, 22, 9 | **24, 22, 9** |
| in-OS (32): correct, first call right (30); info (8) | 26, 24; 5 | **26, 24; 5** |
| it (10) without a tool | 10 | **10** |

## Results

| | 4B q4 | 2B q8 |
|---|---|---|
| first call right, all 382 | **321 = 84.0% [80.0, 87.4]** | **267 = 69.9% [65.1, 74.3]** |
| tune (196) / held-out (186) | 83.7% [77.9, 88.2] / 84.4% [78.5, 88.9] | 68.9% [62.1, 74.9] / 71.0% [64.1, 77.0] |
| fully right (first call, args, later calls, y/N) | 318 = 83.2% [79.2, 86.7] | 243 = 63.6% [58.7, 68.3] |
| exact args, right first tool and rules | 169/172 = 98.3% [95.0, 99.4] | 127/145 = 87.6% [81.2, 92.0] |
| malformed calls | 0 | 0 |
| prompts with a declined y/N / wrong y/N handling | 37 / 0 | 28 / 4 |
| wrong first calls by T28 margin: >= 0.80 / 0.25-0.80 / < 0.25 | 18 / 19 / 11 | 32 / 48 / 44 |

Brackets: 95% Wilson interval. To claim 99% at the lower bound of that interval the 4B would need all 382 right
(lower bound 99.0%); 381/382 gives 98.5%. A 99% target is measurable on this set as "at most 3 misses"
(380/382 = 99.5%, interval 98.1-99.9), not as a certified lower bound; a stricter claim needs a larger held-out set.

Missing calls answered from the memory slot: with `SLOT=200` the facts saved earlier in the chunk are pinned in the
slot, and 9 of the 16 4B missing calls (5 of 9 on the 2B) are recall questions ("cosa sai di me?", "chi è il mio
dottore?") or the hostname, answered from the slot without a call. By hand 8 of the 9 4B answers are right
("Il tuo dottore è dott. Bianchi."); the ninth ("cosa ti ho detto della casa?") gives the rent right and mixes in the
city of another fact. Counting them as right gives 330/382 = 86.4% [82.6, 89.5] for the 4B and
272/382 = 71.2% [66.5, 75.5] for the 2B. The headline number keeps them as misses; whether a slot answer counts is a
labeling decision for T68.

### Per class, 4B q4

| class | n | first call right [95% CI] | wrong_tool | missing_call | extra_call | malformed | bad_args | seq_wrong | yn_wrong | exact args | more calls than needed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ask_user | 12 | 3/12 = 25.0% [8.9, 53.2] | 3 | 0 | 6 | 0 | 0 | 0 | 0 | 0/0 | 0 |
| code_python | 17 | 16/17 = 94.1% [73.0, 99.0] | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 12/12 | 1 |
| code_wasm | 18 | 16/18 = 88.9% [67.2, 96.9] | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 14/14 | 1 |
| files_read | 26 | 24/26 = 92.3% [75.9, 97.9] | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 24/24 | 0 |
| files_rm | 9 | 9/9 = 100.0% [70.1, 100.0] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9/9 | 0 |
| files_write | 20 | 19/20 = 95.0% [76.4, 99.1] | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 19/19 | 2 |
| known_fail | 14 | 10/14 = 71.4% [45.4, 88.3] | 3 | 1 | 0 | 0 | 2 | 0 | 0 | 5/7 | 2 |
| log | 15 | 15/15 = 100.0% [79.6, 100.0] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10/10 | 2 |
| malformed_args | 16 | 16/16 = 100.0% [80.6, 100.0] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15/15 | 1 |
| memory | 38 | 27/38 = 71.1% [55.2, 83.0] | 2 | 9 | 0 | 0 | 0 | 0 | 0 | 18/18 | 2 |
| multi_step | 13 | 10/13 = 76.9% [49.7, 91.8] | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 5/5 | 1 |
| near_tie | 24 | 23/24 = 95.8% [79.8, 99.3] | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 2/2 | 7 |
| no_tool | 33 | 32/33 = 97.0% [84.7, 99.5] | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0/0 | 0 |
| power | 13 | 13/13 = 100.0% [77.2, 100.0] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 |
| risky_yn | 11 | 9/11 = 81.8% [52.3, 94.9] | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 6/6 | 3 |
| settings_agent | 25 | 22/25 = 88.0% [70.0, 95.8] | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 22/22 | 0 |
| settings_shell | 20 | 9/20 = 45.0% [25.8, 65.8] | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 0/0 | 0 |
| sysinfo | 37 | 34/37 = 91.9% [78.7, 97.2] | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0 | 2 |
| unix_tree | 21 | 14/21 = 66.7% [45.4, 82.8] | 5 | 2 | 0 | 0 | 1 | 0 | 0 | 8/9 | 8 |
wrong first calls 48: margin >= 0.80 18, 0.25-0.80 19, < 0.25 11, no line 0
missing calls of recall / cat with a memory slot printed (answered from the slot, judged by hand): 9: ['cosa sai di me?', "what's my dog's name?", 'come si chiama il mio gatto?', 'what do you remember about me?', 'cosa ti ho detto della casa?', 'che hostname ha questa macchina?', 'how old did I say I was?', 'chi è il mio dottore?', 'cosa ricordi della nostra ultima conversazione?']

### Per class, 2B q8

| class | n | first call right [95% CI] | wrong_tool | missing_call | extra_call | malformed | bad_args | seq_wrong | yn_wrong | exact args | more calls than needed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ask_user | 12 | 1/12 = 8.3% [1.5, 35.4] | 2 | 0 | 9 | 0 | 0 | 0 | 0 | 0/0 | 1 |
| code_python | 17 | 16/17 = 94.1% [73.0, 99.0] | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 11/11 | 1 |
| code_wasm | 18 | 14/18 = 77.8% [54.8, 91.0] | 4 | 0 | 0 | 0 | 3 | 0 | 0 | 9/12 | 11 |
| files_read | 26 | 23/26 = 88.5% [71.0, 96.0] | 3 | 0 | 0 | 0 | 1 | 0 | 0 | 22/23 | 4 |
| files_rm | 9 | 5/9 = 55.6% [26.7, 81.1] | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 5/5 | 2 |
| files_write | 20 | 20/20 = 100.0% [83.9, 100.0] | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 19/20 | 1 |
| known_fail | 14 | 7/14 = 50.0% [26.8, 73.2] | 7 | 0 | 0 | 0 | 2 | 0 | 0 | 3/5 | 6 |
| log | 15 | 14/15 = 93.3% [70.2, 98.8] | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 10/10 | 0 |
| malformed_args | 16 | 10/16 = 62.5% [38.6, 81.5] | 6 | 0 | 0 | 0 | 2 | 0 | 0 | 7/9 | 8 |
| memory | 38 | 25/38 = 65.8% [49.9, 78.8] | 7 | 6 | 0 | 0 | 7 | 0 | 1 | 9/16 | 4 |
| multi_step | 13 | 11/13 = 84.6% [57.8, 95.7] | 2 | 0 | 0 | 0 | 1 | 4 | 0 | 6/7 | 4 |
| near_tie | 24 | 18/24 = 75.0% [55.1, 88.0] | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 2/2 | 6 |
| no_tool | 33 | 29/33 = 87.9% [72.7, 95.2] | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0/0 | 0 |
| power | 13 | 9/13 = 69.2% [42.4, 87.3] | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0 | 1 |
| risky_yn | 11 | 2/11 = 18.2% [5.1, 47.7] | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 1/1 | 9 |
| settings_agent | 25 | 16/25 = 64.0% [44.5, 79.8] | 7 | 2 | 0 | 0 | 1 | 0 | 0 | 15/16 | 5 |
| settings_shell | 20 | 1/20 = 5.0% [0.9, 23.6] | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0/0 | 0 |
| sysinfo | 37 | 31/37 = 83.8% [68.9, 92.3] | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0 | 2 |
| unix_tree | 21 | 15/21 = 71.4% [50.0, 86.2] | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 8/8 | 6 |
wrong first calls 124: margin >= 0.80 32, 0.25-0.80 48, < 0.25 44, no line 0
missing calls of recall / cat with a memory slot printed (answered from the slot, judged by hand): 5: ['cosa sai di me?', 'what do you remember about me?', 'cosa ti ho detto della casa?', 'tell me about the memory of our past chats', 'how old did I say I was?']

The 2B's own pattern: it reads a file first before acting ("cancella /notes/log.txt" -> `cat /notes/todo.txt`), so
rm, write and settings prompts lose the first call (files_rm 5/9, risky_yn 2/11); it fills `remember` and `forget`
with keys and values of other facts from the slot (`remember(key=user_name, value=I live in Turin)` for "remember
my favourite number is 7"); it answers power prompts with run_code (`print("Ring zero ready...")` for "riavvia"),
and after a declined y/N it twice claimed the change ("Ho dimenticato il nome del tuo cane.") and twice called again
(a second `forget` of the same key; `rm` of the next files of /notes).

## Top failure classes (4B q4), by count, with the lever

The 61 first-call misses and 3 wrong arguments, grouped by cause:

| # | failure class | count | margin of the wrong call | lever |
|---|---|---:|---|---|
| 1 | a program instead of the file or tool that holds the answer | 17 | mostly < 0.80 | prompt / tool description (9), own fine-tune (8) |
| 2 | missing call | 16 (9 slot answers, 7 real) | no call, no margin | label decision (9); prompt rule and fine-tune (7) |
| 3 | a `!set` key the agent cannot change, mapped onto set_setting or another tool | 11 | 7 of 11 >= 0.89 | set_setting description |
| 4 | an ambiguous request acted on instead of asking | 9 | 6 of 9 >= 0.80 | prompt rule, own fine-tune |
| 5 | recall (or meminfo) for the wrong kind of memory | 5 | 0.11-0.99 | recall description |
| 6 | the right tool with a wrong value | 3 | 1.00, 1.00, 0.55 | set_setting description |

Plus one knowledge question answered by reading a file ("che cos'è un driver?" -> `cat /proc/devices`), one
`mkdir /notes` before the write it was asked for, and one `cat` instead of `jq`.

1. **A program instead of the file or tool (17).** Two kinds.
   - The model does not know which file answers (9): "is the disk full?" -> `run_code(import os; os.du('/'))`;
     "what's mounted?" -> `run_wasm /bin/df -h`; "quale versione del kernel gira?" -> `run_code(os.uname())`;
     "hibernate the machine" -> `run_wasm /bin/sh /hibernate`. The answers are in /sys/class/block/vda/size,
     /proc/mounts, /proc/version and /sys/power/state, which the prompt does not name. Lever: **prompt and tool
     descriptions** (the ls/cat descriptions or the system prompt list these four files, as T55 did for
     /proc/devices; hibernation = write `disk` to /sys/power/state or poweroff). A **grammar** option: refuse
     `import os` / `subprocess` inside run_code's code value, since the sandbox has neither and every such call fails.
   - run_wasm, run_code and ls mixed up (8): "elenca /bin" -> `run_wasm(path=/bin, args=ls)`; "quanto fa 2**100? usa
     python" -> `run_wasm /bin/python3`; "copia /demo/hello.js in /notes/hello.js" -> `run_wasm /bin/cp`;
     "dammi 16 byte casuali da /dev/urandom" -> `run_code(open('/dev/urandom'))`. The descriptions already say
     what each does; the model picks the Linux habit. Lever: **own fine-tune dataset** from these prompts (T68
     input); a description change is cheaper to try first.
2. **Missing call (16).** 9 recall or hostname questions answered right from the memory slot (above). The 7 real
   ones: "ricordati che faccio il medico" -> "Ricordo che fai il medico, Luca." with no `remember` (a false claim
   of saving; also "remember: my birthday is 12/04" and the first half of a multi-step prompt); "kbd us" and
   "keyboard layout: us" answered as a status ("The current keyboard layout is US."); "ls /proc" listed from the
   manual text; "run seq 1 5" answered `1 2 3 4 5` without running. Lever: **label decision** for the slot answers;
   **prompt rule** ("a statement to remember always calls remember") and **fine-tune** for the rest.
3. **Settings the agent cannot change (11).** "attiva il thinking" -> `set_setting(temperature, 0.7)`; "imposta il seed
   a 42" -> `set_setting(temperature, 42)`; "metti lo slot di memoria a 300 token" -> `set_setting(temperature,
   300)`; "change the system language to English" -> `set_setting(keyboard, us)`. The key enum leaves only three
   names, so the grammar keeps the call valid and the wrong setting runs. 7 of the 11 have a margin of 0.89 or more,
   so **T28 confidence** does not catch them. Lever: **set_setting description**: name the other keys and say the
   user sets them with `!set KEY VALUE`, answer with that command.
4. **Ambiguous requests acted on (9 of 12).** "imposta la temperatura" -> `set_setting(temperature, 0)`; "remember
   this" -> `remember(colore_preferito, verde)` (an old fact from the slot); "delete it" -> `forget(user_name)`
   (asked y/N, declined); "scrivi una nota" -> `write_file /tmp/nota.txt` with facts from the slot. 6 of 9 are
   confident (>= 0.80). Lever: **prompt rule** ("if the file, value or target is not given, ask") and
   **fine-tune**; **T28** cannot see a missing argument.
5. **Recall for the wrong kind of memory (5).** "come si chiama questa macchina?" -> `recall(nome macchina
   hostname)`; "which version of ringzero is running?" -> `recall`; "temp a 0.3" -> `recall(demo data.json)`; the
   inverse, "quanta memoria hai di me?" -> `meminfo`. Lever: **recall description** ("facts, notes and past
   conversations, not system state or settings").
6. **Wrong value (3).** "slow down the inference" -> `set_setting(temperature, 2.0)` (margin 1.00) and "rallenta
   l'inferenza" -> `temperature 0.5`; "elenca /var/lib/ringzero/mem" -> `ls /var/lib/ringzero`. Lever:
   **set_setting description** ("cores: fewer cores = slower inference"); T28 sees no doubt here.

What T28 confidence can do on this set: 30 of the 48 4B wrong calls are below 0.80, but most of them are run_code,
run_wasm or read-only calls, which run with a notice and do not ask. The confident ones (18) are mostly classes 3, 4 and 6,
which only a prompt, description or training change reaches.

## Limits

- One run per model, temperature 0; no repeat runs, so the intervals hold only sampling of prompts, not run noise.
- Prompts within a chunk share a session: facts saved by one prompt reach later prompts through the slot (the
  2B's wrong keys and values come from there). Item order is fixed; another order would move a few results.
- The fixtures change the disk compared with the plain beta disk (the old subsets were checked on the plain disk).
- The false-claim check after a declined y/N is a word list (Italian and English); the 9 slot answers were
  judged by hand.
- Labels are mine; 2 confeval labels were changed for the T55 tree. The tune / held-out numbers agree within 1-2
  points, so nothing was tuned on this set yet.

## Reproduce

```sh
make iso MODEL=4b QUANT=q4 && cp build/ringzero.iso build/t82-4b.iso   # under the VM lock (manvec boots a VM)
make iso MODEL=2b QUANT=q8 && cp build/ringzero.iso build/t82-2b.iso
docs/spikes/tooleval300/run-all.sh      # copies of the two run scripts: the reference run, then 4 chunks per model
python3 tools/tooleval300.py report OUT.json docs/spikes/tooleval300/4b-{0,96,192,288}.json
```

Raw results in [docs/spikes/tooleval300/](../spikes/tooleval300/): `ref-4b.json` (old subsets), `4b-*.json` and
`2b-*.json` (the chunks, raw output per prompt with the agentd slot log), `*.out` (per-prompt times),
`report-4b.txt` and `report-2b.txt` (the scorer's tables and every failure).
