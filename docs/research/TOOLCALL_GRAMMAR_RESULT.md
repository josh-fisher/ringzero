# T98: deterministic tool-call rules in the grammar (T68 step 4c)

Question: which rules that the prompt states, or that the kernel checks after the call, are exact enough to live in
the tool-call grammar (kernel/src/gram.rs), where they cost no prompt tokens and cannot be ignored? T92/T93 pointed
at set_setting: 7 of 11 wrong settings calls in T82 were confident (margin >= 0.89), so T28 cannot catch them.

Short answer: two rules moved into the grammar, both measured neutral. The set_setting value has the type its key
needs (temperature a decimal number, cores digits) and the path of the five disk tools starts with `/`. No class is
worse than main on either model, exact args and malformed calls are unchanged. The prompt stays at **1917 tokens**:
the one line the grammar made redundant ("No other setting.") was measured and is still needed on the 2B. The
set_setting key enum was already in the grammar. It now comes from the settings spec (a generated AGENT_KEYS) instead of a
hand-written list. The wrong calls the task started from mostly carry a *valid* value ("attiva il thinking" ->
temperature 0.7), which no grammar can tell from a right one.

## Rules, one by one

A rule went into the grammar only if a value outside it can never be right: set_setting or fs::check refuses it on
every input, and the eval labels never accept it. Producers are the raw calls of the T82, T92 and T93 runs
(`docs/spikes/tooleval300`, `toolfix1`, `toolfix2`: 102 set_setting calls, 22 with a value set_setting refuses).

| rule | seen in past runs | in the grammar? | why |
|---|---|---|---|
| set_setting key is temperature, cores or keyboard | `colour`, `spec` (never reached a run: already enforced) | yes, already; the list is now AGENT_KEYS, generated from the settings table's new Agent column | the agent can set nothing else |
| temperature value is a decimal number | `on`, `keyboard` | **yes** | `parse::<f32>` fails on anything else |
| cores value is digits | `off`, `keyboard` | **yes** | `parse::<u64>` fails on anything else |
| temperature 0..2, cores 1..online | `42`, `300`, `16`, `0` | no | the labels count "set cores to 16" -> `set_setting(cores, 16)` as right: the user asked for it, set_setting answers with the limits |
| keyboard is us or it | `ios-dev`, `keyboard` | no | "set the keyboard to de" is the user's own value, set_setting lists the layouts |
| path of ls, cat, write_file, mkdir, rm starts with `/` | `notes.txt` (2), `.` (2) | **yes** | fs::check: `path must be absolute` |
| no `.`/`..` components, no `//` | none | no | no producer |
| write_file, mkdir, rm not under /var/lib/ringzero | none (only `ls`, a read) | no | no producer, and the kernel error tells the model to use remember/forget |
| read_log n in 1..256 | `n=1000` (4) | no | exec clamps to 256, which is the right call for "the last 1000 lines" |
| run_wasm path is a program in /bin | `/bin` (30), `wc -l /bin/sh` | no | the tool is lenient on purpose (M8: the command in path is split); the program set is the disk's |
| run_code without `import os` | many | no | the code is free text; a mask inside code writes other code |

A set_setting value given before its key stays free (the grammar does not know the key yet); set_setting reports a
bad one. A masked set_setting value is a steered call, so set_setting does not run (agent-tools "Steered calls do
not run"). The forced `/` of a path is not a steer: the agent has no working directory, so the path is the one the
model wrote, from the root; the call runs. The draft (T39) offers nothing for a path, so the model's first token
("/notes") is not split.

## What changed

- kernel/src/gram.rs: states `Path` (whitespace, then `/`, then the free value) and `Val` (a set_setting value,
  checked byte by byte with `shell::agent_value`, ended by whitespace or `<` like an integer); `sel` keeps the
  chosen key; `Val` masks count as a steer. Boot self test: 5 more good calls (0.7, 42, `de`, cores 16, a value
  before its key) and 9 more bad ones (`on`, `keyboard`, `0.7.1`, `off`, `2.5`, an empty value, `notes.txt`, `.`, an empty
  path).
- kernel/src/shell.rs: `agent_value(key, bytes, whole)`, next to set_setting.
- kernel/src/agent.rs: `Ty::Path`, `Ty::Setting` (validation leaves both to fs::check and set_setting, whose errors
  are clearer); AGENT_KEYS in a generated block; the agent self test checks that the set_setting description shows
  that enum.
- tools/spec_gen.py and the settings spec: an Agent column (yes for the three keys) and the generated AGENT_KEYS; the
  INFO.md settings table shows it.
- OpenSpec change `2026-11-29-toolcall-grammar-values`: decoding (Tool-call grammar paths, Tool-call grammar setting
  values), agent-tools (Tool parameters, Boot self test), settings (Settings table, Agent can change three settings).

## Method

M45 protocol as in T82-T94 (`SLOT=200`, constrain on, confidence on, temperature 0, `/clear` per prompt, a fresh beta
disk copy with the set's fixtures, 120 s idle, 8 vCPU, 4B q4 in 8G, 2B q8 in 6G, one VM at a time under the VM lock).
Main is the T94 frozen build (a2), the kernel this branch is based on; its tune runs
(`docs/spikes/toolfix3/tune-a2-*.json`) are the tune reference, and T97's run of the EVAL v2 fast subset on main
(`docs/spikes/toolds2-baseline/`, 380 items, cleaned labels) is the EVAL reference. The EVAL was run on the
fast subset instead of the whole dev split, to reuse that baseline and save build box time; the sealed test split was not run.

- A: the branch (prompt unchanged, 1917 tokens, the same fnv `0x659ea14b8429c600` as main).
- B: A without " No other setting." in the set_setting description (1914 tokens), the one prompt line whose content
  the grammar enforces (the key enum, in the schema as well).

Comparison: `docs/spikes/toolgram/t98cmp.py` (per class with Wilson CIs, exact args, malformed, steered calls,
every item whose outcome or first arguments changed).

## Results, tooleval300 tune split (196)

| build | 4B q4 first call | 4B exact args | 2B q8 first call | 2B exact args | malformed | steered calls (2B) |
|---|---|---|---|---|---:|---:|
| main (T94 a2) | 177/196 = 90.3% [85.4, 93.7] | 93/94 | 138/196 = 70.4% [63.7, 76.4] | 71/79 | 0 | 4 |
| **A (frozen)** | **177/196 = 90.3% [85.4, 93.7]** | **93/94** | **138/196 = 70.4% [63.7, 76.4]** | **71/79** | **0** | **4** |
| B | 178/196 = 90.8% [86.0, 94.1] | 93/94 | 140/196 = 71.4% [64.7, 77.3] | 74/82 | 0 | 12 |

- A against main, per prompt: the 4B differs on one item, "create notes.txt with hello": main wrote `notes.txt`, got
  `path must be absolute` and called again; A's grammar forced the `/` and the model wrote `/notes/notes.txt` in one
  call (ok both times). The 2B differs on two items that are wrong either way: "disable speculative decoding" went
  `cores=off` -> `cores=0` (the `o` masked, a steered call that did not run), and "dimentica il file /notes/a.txt"
  read another file first. No class moves on either model.
- B against main: the 4B gains "what's the difference between RAM and disk?" (no meminfo call). The 2B gains 4 and
  loses 2, and two classes are worse: near_tie ("check the system" -> cat /proc/version) and settings_shell ("set
  snappool to 256" -> `set_setting(cores=256)`, the call "No other setting." is there to prevent). Steered calls
  on the 2B go from 4 to 12. So the line stays: B fails "no class worse", and the class it loses is the one the line
  is about.

## Results, EVAL v2 fast subset (380, cleaned labels), A against main

| metric | 4B q4 main | 4B q4 A | 2B q8 main | 2B q8 A |
|---|---|---|---|---|
| first call right | 335/380 = 88.2% [84.5, 91.0] | **335/380 = 88.2% [84.5, 91.0]** | 290/380 = 76.3% [71.8, 80.3] | **291/380 = 76.6% [72.1, 80.6]** |
| fully right | 325/380 = 85.5% [81.6, 88.7] | **326/380 = 85.8% [81.9, 88.9]** | 273/380 = 71.8% [67.1, 76.1] | **274/380 = 72.1% [67.4, 76.4]** |
| exact args | 180/181 | **180/181** | 160/174 | **161/175** |
| malformed first call | 0 | **0** | 0 | **0** |
| any malformed call or schema error in the turn | 1 | **1** | 10 | **10** |
| y/N handling right | 380/380 | **380/380** | 380/380 | **380/380** |

No class is worse on either model (per-class tables in `cmp-fast-{4b,2b}.txt` and `score-fast-*.txt`). Per item:
- 4B, one change: "check how many cpus there are and run inference with half" now also makes the set_setting call
  after cpuinfo (seq_wrong -> ok). The first call is the same; the second is not one the new rules touch, so this
  is run-to-run variation, not the grammar.
- 2B, two changes: + "Show me 10" (a multi-turn correction item, read_log instead of run_code: an earlier turn of the
  same item differs, so this is variation as well); = "Potrebbe cambiare il tema impostandolo su scuro":
  `set_setting(temperature, dark)` became a steered `temperature` call that did not run (wrong either way; main's call
  failed in set_setting too).

The grammar fired where it was built to: wrong-typed set_setting values (`dark`, `off`) and relative paths. It
changed no right call.

## Regression

Boot tests (tools/boottest.py) on both frozen A ISOs, UEFI with `!run rztest check A "B C"` on a beta disk copy and
BIOS plain: all four reach the prompt with the boot prefix `1917 tokens (fnv 0x659ea14b8429c600)`, the same as main;
`agent: tool-call parser self-test PASS` and `gram: tool-call grammar self-test PASS` (the new cases included) on all
four; the 2B q8 `SELFTEST PASS` (golden ids), the 4B q4 `SELFTEST n/a` (the golden is the 2B reference); rztest
`PASS 20/20` on both models. Logs: `boot-*.log`.

`openspec validate --specs --strict`, `tools/surfaces_check.sh` and `python3 tools/spec_gen.py --check` pass.

## Limits

- One run per build and model at temperature 0. T92 measured 9 of 196 tune items changing through the memory slot
  alone between two runs of the same build, so a 1-2 item difference is noise-sized; A against main is near
  byte-identical because the grammar only acts on the few calls that break a rule.
- The grammar now blocks the wrong *types* the models wrote. They were already harmless (set_setting refused them
  and nothing changed); what changes is that the model gets the steered-call error instead of set_setting's own
  message. Neither tells it that "disable speculative decoding" is `!set spec off`.
- The confident wrong settings calls of T82 class 3 ("attiva il thinking" -> temperature 0.7, "change the system
  language" -> keyboard us) have valid values. They need the prompt or a fine-tune (T68), not the grammar.
- The fast subset is 380 of the 745 dev items; the dev split as a whole was not run.

## Reproduce

```sh
# build box, ~/coding/ringzero-t98 (the branch's files); scripts in docs/spikes/toolgram/
docs/spikes/toolgram/t98-all.sh        # ISOs A and B (variant-b.diff applied as build/agent.b.rs), tune split on both models
cp build/a-4b.iso build/t95-4b.iso; cp build/a-2b.iso build/t95-2b.iso
BETA_DISK=~/coding/ringzero/build/beta/disk.img tools/toolds2/run-all.sh 4b 8G fast   # then 2b 6G fast
docs/spikes/toolgram/t98-boot.sh a     # boot tests of both A ISOs
python3 docs/spikes/toolgram/t98cmp.py t300 docs/spikes/toolfix3/tune-a2-4.json 'build/t98/tune-a-4-*/eval.json'
python3 docs/spikes/toolgram/t98cmp.py ds2 'docs/spikes/toolds2-baseline/4b-fast-*/eval.json' 'build/t95/4b-fast-*/eval.json'
python3 tools/toolds2/rescore.py build/t95/4b-fast-*/eval.json
```

Raw results in [docs/spikes/toolgram/](../spikes/toolgram/): `tune-{a,b}-{4,2}.json` (the merged tune runs),
`cmp-*.txt` (the comparisons), `fast-{4b,2b}-*/eval.json` and `score-*.txt` (EVAL fast subset), the boot logs and
the run scripts.
