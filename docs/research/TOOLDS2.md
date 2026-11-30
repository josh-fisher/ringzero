# T95: tool-call data v2, a sealed EVAL and a LoRA-ready TRAIN set (T68)

Question: can the tool-call eval resolve 1% steps on many more user styles than T82's 382 prompts, and can the same
pipeline produce training data in the exact in-OS format for a LoRA of the 4B q4 and 2B q8 working models?

Short answer: yes, both exist. **EVAL: 1,501 items** over 27 classes (the 19 of T82 and 8 new ones), 255 of them (17.0%)
written by hand in registers the generator never writes; a sealed test split of 756, a dev split of 745 and a
stratified fast subset of 400 inside dev. **TRAIN: 14,844 records** in the exact in-OS text (boot prefix, memory
slot, chat template, grammar-valid calls), covering first calls, next calls of chained requests, asks, plain
answers, the declined-turn flow and answers after tool results. Every target call passes a port of the kernel's
grammar automaton, the schema check and the tools' own value rules (14,711 calls, 0 failing); no hard leak between
TRAIN, EVAL and tooleval300; the local label judge agrees with 85.4% of 2,339 labels after a blind second pass
(67.6% on the first pass, most of its no's were judge errors, read by hand). The in-OS run was not done: the fast
set is about 65 min on the 4B q4 and 43 min on the 2B q8, the full set about 4.1 h and 2.7 h [E].

Numbers are measured unless marked **[E]**. No model ran on the Mac or on the build box; every model job ran on one
GPU host of the fleet. Nothing in this task ran ringzero: the in-OS run is specified below, not done.

## Format: what the model sees

`tools/toolds2/fmt.py` reads the system prompt, the 18 tool schemas, the chat template head and tail, the declined
text and the memory slot header from `kernel/src/agent.rs` and `agentd.rs` at import, so the data cannot drift from
the kernel. The boot prefix it builds is **1917 tokens** with the Qwen3.5-4B and the Qwen3.5-2B tokenizers, the same
count as the kernel's boot line (`system prompt + 18 tools = 1917 tokens`, T93). A turn is laid out as in
`agent.rs ask` and `llm.rs generate`:

```
<boot prefix: system turn with the tools and SYSTEM, closed by <|im_end|>>
<|im_start|>user
[memory from earlier conversations, kept by the kernel; use it to answer]     (first message of a conversation only)
- key: value
                                                                              (blank line)
MESSAGE<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
</function>
</tool_call><|im_end|>                                       (generation stops at </tool_call>; the kernel feeds <|im_end|>)
<|im_start|>user
<tool_response>
RESULT
</tool_response>
(Answer in the language of my message.)<|im_end|>
<|im_start|>assistant ... ANSWER<|im_end|>
```

After a no to a tool's own y/N (rm, forget, poweroff, reboot, hibernation) the kernel ends the turn (T93): the tool
response without the suffix, then the assistant turn `Not done: you answered no, so TOOL did not run. Nothing was
changed.`, written by the kernel. A no to a `[confidence]` question goes back to the model with the `NOT RUN` text and
the model answers. Both flows are in TRAIN.

## Validator (tools/toolds2/validate.py)

Every call in the data passes three layers; `validate.py selftest` checks them on hand cases.

- **grammar**: the byte automaton of `kernel/src/gram.rs` (`G::step`) ported state by state, run over the bytes
  between `<tool_call>` and `</tool_call>`: a known tool, each parameter at most once, enum values, integers, every
  required parameter before `</function>`, at most 4 whitespace bytes between parts, free values without
  `</function>`, `<parameter=` or special-token text;
- **schema**: `agent.rs validate` (unknown tool or parameter, bad enum or integer, missing parameter);
- **agent**: what the tool would do with the value, so no target teaches a failing call: set_setting values the
  shell accepts, remember keys and values as `agentd::norm_key`, `norm_value` and `grounded` check them (the value
  must come from the user's text of the session), absolute paths without `..`, no write under /var/lib/ringzero,
  run_wasm only programs of /bin (python3 only with a .py file), run_code without os, files or disk imports.

Argument rules of an EVAL item use `confeval.rules_ok`, the function tooleval300 uses.

## EVAL design

Classes: the 19 of T82 (docs/research/TOOLEVAL_300.md) and 8 new ones:

| new class | what it tests |
|---|---|
| multi_turn | an earlier turn read a file or the machine state and its result came back; the follow-up needs another call on the same target ("ok, now delete it", "copy it to X", "what else is in that folder?") |
| chained | one message where the second call needs the first result (list a folder then read a file found there, read the cores then set half of them, read a file then remember its first line) |
| correction | "no, I meant X" after a scripted turn, or a change of mind inside one message ("delete X, actually no, just show it") |
| long_noisy | the request after one or two sentences about something else |
| mixed_lang | Italian and English in one message |
| typo | one or two typos outside the protected tokens |
| indirect | "I wonder how much memory is free", "it would be nice to know ..." |
| slot_answer | a question about a fact of the eval persona, which is in the memory slot: `recall` or an answer from the slot is right, and a no-call answer must contain the fact (`answer_has`) |

Each item (`docs/spikes/toolds2/eval_{test,dev}.jsonl`) has the scored message, `expect` (the accepted first calls in
tooleval300 syntax: a tool, `tool /path`, `-` = an answer without a tool is also right, empty = no tool is the only
right answer), `args` (first-call rules, `=exact` or `~contains`, alternatives with `|`), `seq` (later calls of
multi-step and chained items), `answer_has` (words a no-call answer must contain: the slot fact, or the `!set KEY`
command for a setting the agent cannot change), `ctx` (the earlier turns with their scripted calls, results and
answers), `slot` (the eval persona), `src` (hand, llm, rule), `style` (the register of a hand item), `split`, `fast`,
and `judge` (the label check below).

The EVAL world (tools/toolds2/world.py) is 17 fixture files and one empty folder under /notes and /home/user
(`ds2eval.py fixtures`; /tmp is emptied at boot, so no fixture lives there) and a persona of 7 facts (user_name Ada,
dog_name Fulmine, city Trento, ...) that the runner saves with `/remember` at the start of every chunk. Reads, rm
questions and follow-ups therefore meet real files and a real memory slot in the OS. No path, file name or name of
the EVAL world is in TRAIN or in tooleval300 (checked below).

Sources:
- **llm** (1177 items): the local model rewrote each rule seed into 3 messages in different registers and personas
  (the 12 English and 7 Italian registers and 18 personas of T75), keeping the seed's protected tokens verbatim;
  a quarter then got rule noise (lowercase, no final punctuation, no accents, one typo), and typo items got one or
  two typos back (a rewrite usually fixes them). New no-tool questions were written by the same model over 16
  topics.
- **rule** (69): a template seed with rule noise, at most a fifth of a class.
- **hand** (255 = 17.0%, `tools/toolds2/hand.py`): written by hand for this task, in registers the
  generator never writes and TRAIN never contains (build.py rejects them): speech-to-text with fillers and
  self-corrections (spoken), chat abbreviations (sms), emoji, shell-like fragments (`free -m`, `cat FILE`, `uname
  -r`, terse), the request after unrelated sentences (buried), annoyed users (emotional), very formal, and regional
  Italian (colloquial). A gap between the hand items and the generated ones after a fine-tune is the style-overfit
  signal of T75.

Selection per class: model rewrites first, at most 2 items per seed, items the judge said no to dropped, about 48
generated items plus the hand items; exact and near duplicates removed (MinHash, Jaccard 0.9); no skeleton or
3-word prefix above 3% (the T75 cap). Splits, stratified by class (hand items spread the same way): **test**
(sealed, never used for tuning), **dev**, and **fast** = a stratified 400 of dev for iteration.

| class | all | test | dev | fast | hand |
|---|---:|---:|---:|---:|---:|
| ask_user | 60 | 30 | 30 | 16 | 11 |
| chained | 40 | 20 | 20 | 11 | 5 |
| code_python | 60 | 30 | 30 | 16 | 9 |
| code_wasm | 59 | 30 | 29 | 16 | 8 |
| correction | 59 | 30 | 29 | 16 | 8 |
| files_read | 66 | 33 | 33 | 17 | 15 |
| files_rm | 48 | 24 | 24 | 13 | 9 |
| files_write | 62 | 31 | 31 | 17 | 11 |
| indirect | 59 | 30 | 29 | 16 | 8 |
| known_fail | 57 | 29 | 28 | 15 | 10 |
| log | 60 | 30 | 30 | 16 | 9 |
| long_noisy | 50 | 25 | 25 | 13 | 7 |
| malformed_args | 57 | 29 | 28 | 15 | 9 |
| memory | 62 | 31 | 31 | 17 | 13 |
| mixed_lang | 49 | 25 | 24 | 13 | 7 |
| multi_step | 53 | 27 | 26 | 14 | 7 |
| multi_turn | 47 | 24 | 23 | 13 | 10 |
| near_tie | 56 | 28 | 28 | 15 | 7 |
| no_tool | 63 | 32 | 31 | 16 | 12 |
| power | 30 | 15 | 15 | 8 | 8 |
| risky_yn | 52 | 26 | 26 | 14 | 7 |
| settings_agent | 57 | 29 | 28 | 15 | 10 |
| settings_shell | 62 | 31 | 31 | 17 | 11 |
| slot_answer | 60 | 30 | 30 | 16 | 9 |
| sysinfo | 64 | 32 | 32 | 16 | 13 |
| typo | 54 | 27 | 27 | 14 | 9 |
| unix_tree | 55 | 28 | 27 | 15 | 13 |
| **all** | **1501** | **756** | **745** | **400** | **255** |

Languages: Italian 796, English 663, mixed 42; 94 items have earlier turns (multi_turn, correction).

Sealed test split, SHA-256 of `docs/spikes/toolds2/eval_test.jsonl` as T95 built it:
`b7c801914421b2621bd89b99bd83bb9aae7d702fb9d733b2ab899d1ffa7d672e`; re-sealed by T96 after the label cleanup (below):
`8d3aece100b8f887b77f8a33ef04881db04a5f136bccacd299d7b9062d24385e`
(`docs/spikes/toolds2/SHA256SUMS` also holds dev, the dropped items and train; `run-all.sh` checks it before a run.)
The table above is the T95 build; the counts after T96 are in "Label cleanup".

## TRAIN design

`docs/spikes/toolds2/train.jsonl`: 14,844 records over a TRAIN world of its own (16 folders, 60 file stems, the other
half of the T75 names, cities, pets, jobs and dishes). A record is one conversation (`conv`: memory slot, turns
with calls and results) whose last assistant output is the target. Kinds:

| kind | target | n |
|---|---|---:|
| call | the first call (fresh conversation or a follow-up) | 12138 |
| next_call | the next call of a chained or multi-step request | 538 |
| answer | a plain answer, an ask, the !set command, a slot answer, a declined-turn answer | 1522 |
| final_answer | the answer after the tool results | 315 |
| conf_declined | the answer after a [confidence] no | 331 |

- **call**: the first call of a fresh conversation or a follow-up (multi_turn, correction), grammar-valid, with an
  optional memory slot of 2 to 6 train-persona facts on 60% of the records (the in-OS default has a slot);
- **next_call**: chained and multi-step, the next call after the scripted earlier results;
- **answer**: no tool fits (chat and knowledge, written by the local model), an ask when the target or value is
  missing (templates naming what is missing), a setting the agent cannot change (the `!set KEY VALUE` command), a
  slot answer;
- **final_answer**: the answer after the tool results, written by the local model from the result;
- **declined**: after a no to a tool's own y/N the kernel ended the turn (T93); the next user message is a retry
  ("yes, do it": the call again, it asks again), a new request, or "did you do it?" (an answer, no call);
- **conf_declined**: a `[confidence]` question answered no: the `NOT RUN` result comes back and the target is a
  short answer that nothing was done, without a retry.

Phrasings: every phrase list of the generator is split by a hash of the template: TRAIN never draws the third that
the EVAL seeds may use, so most EVAL phrasings are unseen in training. (The first EVAL seeds were drawn before the
split from all phrasings; the TRAIN records that leak into the selected EVAL are dropped by the contamination
check.) Classes are capped at 900 records; the T82 failure classes have their own generators (known_fail: disk
space, `/bin` listing, "2**N in python", a statement to remember, copy as cat + write_file, hostname, /dev/urandom,
kernel version; ask_user; settings_shell).

| class | records |
|---|---:|
| after_result | 519 |
| ask_user | 383 |
| chained | 430 |
| code_python | 740 |
| code_wasm | 659 |
| correction | 333 |
| declined | 544 |
| files_read | 678 |
| files_rm | 722 |
| files_write | 573 |
| indirect | 640 |
| known_fail | 900 |
| log | 416 |
| long_noisy | 595 |
| malformed_args | 637 |
| memory | 531 |
| mixed_lang | 640 |
| multi_step | 281 |
| multi_turn | 327 |
| near_tie | 280 |
| no_tool | 439 |
| power | 366 |
| risky_yn | 687 |
| settings_agent | 391 |
| settings_shell | 369 |
| slot_answer | 310 |
| sysinfo | 396 |
| typo | 677 |
| unix_tree | 381 |
| **all** | **14844** |

Sources: rule 12,761, llm 2,083 (model rewrites, no-tool questions and answers); Italian 7,089, English 7,115,
mixed 640. Targets: cat 2900, write_file 2764, answer 1522, rm 1293, run_code 1022, run_wasm 680, remember 677, read_log 667, set_setting 662, ls 348, conf_declined 331, meminfo 320, final_answer 315, poweroff 275, reboot 216, recall 190, uptime 189, cpuinfo 172, forget 158, mkdir 124, list_cores 19.

## Generation

- Generator model: **Qwen3.5-9B** (`qwen3.5:9b` in ollama, Q4_K_M GGUF, 9.7B parameters), **Apache-2.0**, on one
  GPU host of the fleet (RTX 3080 Laptop, 16 GB) through `tools/toolds2/llm_job.py` (stdlib client, 4 parallel
  requests, thinking off, temperature 0.8 for rewrites, 0.3 for answers, 0 for the judge). It is the strongest open
  model on the host that fits its 16 GB, of the same Qwen3.5 family as the 4B and 2B targets and 2 to 5 times
  larger; a 14B-class model would also fit at 4 bits [E] but was not on the host, and the thermally limited GPU
  (about 24 to 30 generated tokens/s per job) ruled out a larger one. Rule-based variation does the rest (templates, rule
  noise, scripted results).
- Stage 1 `gen.py seeds` (rules, no model), stage 2 `prompts.py` + `llm_job.py` (rewrites, no-tool questions,
  answers, judge), stage 3 `build.py assemble` and `final` (filters, dedup, caps, validator, contamination, splits).
- Jobs (one GPU host, one job at a time; rc, wall, generated tokens, throughput; peaks as read on the host):

| job | what | rc | wall | tokens | tok/s |
|---|---|---|---:|---:|---:|
| A1 | 1,019 EVAL rewrite prompts | stopped by me once the EVAL rows were done (the shell was killed with the client: no rc line) | about 33 min | [E] 30k | 27 to 45 |
| A2 | 120 no-tool question prompts, 900 TRAIN rewrites | 0 | 2,866 s | 67,611 | 23.6 |
| B1 | judge pass 1, 391 prompts of 6 items | 0 | 884 s | 26,728 | 30.3 |
| B2 | judge pass 2 (757), answers (930) | 0 | 2,281 s | 53,347 | 23.4 |

  Peaks: GPU 89 C (the guard pauses at 95), SM clock throttled down to 315 to 435 MHz, VRAM 6.6 GB for the model
  (9.8 GB while 4 requests ran early in A1), host memory available never under 12.3 GB (the model runs in the host's
  ollama service; the job itself is a small Python client). No job hit the 1 h limit; no refusal (rc 75) from the
  host. Between B1's attempts the Mac stopped receiving the fleet beacons for about 40 min (every host showed
  offline); one launch was refused by the client (fail closed) and the job was started once the table came back.

## Quality gates

Report: `docs/spikes/toolds2/report.md` (tables) and `report.json`; contamination: `contamination.json`.

| gate | result |
|---|---|
| schema and grammar validation of every target call | **14,711 calls in 16,345 records (TRAIN plus EVAL scripted turns), 0 failing**; 877 EVAL label calls checked at assembly, 0 failing. 483 TRAIN records were dropped by the agent layer before that: 480 remember values not grounded in the user's text (the "read FILE and remember its first line" chain: agentd refuses a value the user did not say, so that target would fail in the OS), 3 values over 120 bytes |
| exact dedup | EVAL 8, TRAIN 713 removed |
| near dedup (MinHash char 4-grams, Jaccard >= 0.9) | EVAL 21, TRAIN 1,654 removed (TRAIN within a kind and a target tool) |
| template cap 3% (skeleton and 3-word prefix) | largest EVAL skeleton 0.27%, 3-word prefix 2.53% ("could you please"); TRAIN skeleton 0.79%, prefix 1.74% (no record had to be removed at the end) |
| T75 filters on the 5,356 model rewrites | 4,999 kept; lang (a translation) 218, must (a protected path or value changed, a corrupted fact) 104, truncated 20, flip (first to second person) 11, register (a style-shift register) 4; then 14 EVAL and 33 TRAIN rewrites that lost a value a rule needs (digits spelled out, the program not named) |
| answers written by the model | 888 of 930 kept: 32 with a number not in the user text or the tool result, 7 with markdown, 2 in the wrong language, 1 with a call |
| class balance | TRAIN 232 to 900 per class (known_fail capped at 900, 165 removed); EVAL 32 to 66 per class |

Diversity (distinct-n on random samples of 1,400 messages, as T75):

| metric | EVAL | TRAIN |
|---|---|---|
| sample | 1400 | 1400 |
| distinct1 | 0.172 | 0.1351 |
| distinct2 | 0.5651 | 0.4102 |
| distinct3 | 0.7761 | 0.5977 |
| unique_texts | 1501 | 13686 |
| distinct_skeletons | 1468 | 9467 |
| mean_words | 10.61 | 9.23 |
| top_skeleton | 'give me the latest x log entries' 0.27%; 'actually x' 0.2%; 'delete home user x actually no just show it to me' 0.2% | 'what s x of x run it in python' 0.79%; 'quanto fa x x fallo in python' 0.69%; 'quanto è il x di x calcolalo in python' 0.67% |
| top_prefix3 | 'could you please' 2.53%; 'i was wondering' 2.13%; 'mi sai dire' 1.53% | 'delete il file' 1.74%; 'non ricordo cosa' 1.71%; 'i can t' 1.67% |

## Contamination

`tools/toolds2/contam.py docs/spikes/toolds2` (exit 0 = no hard leak), against all 382 items of tooleval300 (its
held-out split included):

| pair | hard leaks |
|---|---|
| TRAIN vs EVAL (exact, 6-gram, user path, entity) | **0** of 14,844 records |
| TRAIN vs tooleval300 (same) | **0** |
| EVAL vs tooleval300 (exact, 6-gram, also the earlier turns) | **0** of 1,501 items |

They are zero because the build drops what leaks: 1,183 TRAIN records for an exact EVAL or tooleval300 message,
3,191 for a shared 6-gram, 860 for a user path, 854 for an entity (a name of the other world); 27 EVAL candidates
and 1 hand item for a tooleval300 message or 6-gram. Reported, not failing: 5,297 TRAIN records share a word 4-gram
with an EVAL message (frames such as "the last 5 lines of the").

## Label judge

The same Qwen3.5-9B read each message (and its earlier turn), a short tool table and the assistant's rules, and
the proposed label in words ("first call: one of rm with path equal to /notes/vecchio.txt"; "no tool call: ask
the user"), 6 items per prompt, temperature 0, and answered yes or no with a reason.

| | judged | agree |
|---|---:|---:|
| pass 1, all labels | 2,339 | 1,582 = 67.6% |
| pass 2 (blind), the pass-1 no's | 757 | 416 = 55.0% |
| **final (pass 1 yes or pass 2 agrees), all** | **2,339** | **1,998 = 85.4%** |
| final, EVAL generated candidates | 1,687 | 1,422 = 84.3% |
| final, the 1,501 EVAL items kept | 1,499 | 1,477 (the 22 no's are hand items, kept) |
| final, hand items | 254 | 232 = 91.3% |
| final, TRAIN sample (call and answer records) | 397 | 343 = 86.4% |

Generated EVAL candidates with a final no were dropped; TRAIN records written by the model with a final no were
dropped (7); rule-built TRAIN records keep their label. Read by hand: 24 random pass-1 no's, 19 of them judge
errors (it called rm's own confirmation, a path with spaces or set_setting cores "not allowed") and 5 real problems
(garbled rewrites, an ambiguous request); the 22 hand items the judge disagreed with, all 22 labels right by the
agent's rules (hostname is /etc/hostname, cores is set_setting), one widened to also accept reading the cores
first; 40 random generated EVAL items after the judge, 37 right and 3 wrong or unclear (two garbled rewrites, one
average with the numbers spelled out, which the lost-value filter now removes). So expect a few percent of noisy
labels in the generated EVAL items [E: 3 of 40].

## Label cleanup (T96)

Goal: labels trustworthy enough to resolve accuracies up to 99%, after the T95 judge agreed with only 85.4% of the
labels and a hand read found about 3 wrong in 40 generated items.

Method: every generated EVAL item (1,246: 1,177 model rewrites and 69 rule items) was read by hand, in batches by
class, against the 18 tool schemas and the system prompt (`fmt.py` reads them from the kernel), the agent-tools,
settings and unix-tree specs and the EVAL world: the expected first call or no-call, the accepted alternatives, the
argument rules, the later calls (`seq`), `answer_has`, and for multi-turn items the scripted earlier results. An item
was dropped when a careful human could defend two answers that the matchers do not both accept and the matchers
cannot be widened without losing what the item tests, or when the rewrite was garbled. No second-opinion model pass
was run: the T95 judge was weak on the agent's own rules, and every decision here is a reading of the item. The 255
hand items were kept except where plainly wrong (two, below). Decisions with their reasons are in
`tools/toolds2/labelfix.py` (`labelfix.py apply docs/spikes/toolds2`, idempotent; `labelfix.py stats`).

Then every remaining item was checked to be satisfiable: an output built from each accepted alternative (with the
argument rules and later calls) scores `ok` under `ds2eval.judge` (1,437 items; the only misses were 6 artifacts of
the synthetic output, a stripped trailing space in a contains rule).

| class | checked | fixed | dropped | left | test | dev | fast | hand |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ask_user | 49 | 2 | 0 | 60 | 30 | 30 | 16 | 11 |
| chained | 35 | 1 | 8 | 32 | 16 | 16 | 9 | 4 |
| code_python | 51 | 14 | 0 | 60 | 30 | 30 | 16 | 9 |
| code_wasm | 51 | 6 | 0 | 59 | 30 | 29 | 16 | 8 |
| correction | 51 | 0 | 0 | 59 | 30 | 29 | 16 | 8 |
| files_read | 51 | 1 | 0 | 66 | 33 | 33 | 17 | 15 |
| files_rm | 39 | 4 | 2 | 46 | 22 | 24 | 13 | 9 |
| files_write | 51 | 5 | 2 | 60 | 29 | 31 | 17 | 11 |
| indirect | 51 | 2 | 2 | 57 | 30 | 27 | 16 | 8 |
| known_fail | 47 | 2 | 3 | 54 | 27 | 27 | 14 | 10 |
| log | 51 | 0 | 0 | 60 | 30 | 30 | 16 | 9 |
| long_noisy | 43 | 5 | 0 | 50 | 25 | 25 | 13 | 7 |
| malformed_args | 48 | 2 | 4 | 53 | 25 | 28 | 15 | 9 |
| memory | 49 | 12 | 6 | 56 | 27 | 29 | 15 | 13 |
| mixed_lang | 42 | 1 | 0 | 49 | 25 | 24 | 13 | 7 |
| multi_step | 46 | 7 | 7 | 46 | 24 | 22 | 11 | 7 |
| multi_turn | 37 | 6 | 3 | 44 | 23 | 21 | 11 | 10 |
| near_tie | 49 | 25 | 2 | 54 | 26 | 28 | 15 | 7 |
| no_tool | 51 | 2 | 0 | 63 | 32 | 31 | 16 | 12 |
| power | 22 | 0 | 1 | 29 | 15 | 14 | 7 | 8 |
| risky_yn | 45 | 3 | 0 | 52 | 26 | 26 | 14 | 7 |
| settings_agent | 47 | 4 | 5 | 52 | 27 | 25 | 12 | 10 |
| settings_shell | 51 | 3 | 3 | 59 | 29 | 30 | 17 | 11 |
| slot_answer | 51 | 0 | 10 | 50 | 27 | 23 | 12 | 9 |
| sysinfo | 51 | 1 | 3 | 61 | 31 | 30 | 15 | 13 |
| typo | 45 | 2 | 2 | 52 | 25 | 27 | 14 | 9 |
| unix_tree | 42 | 6 | 1 | 54 | 28 | 26 | 14 | 13 |
| **all** | **1246** | **116** | **64** | **1437** | **722** | **715** | **380** | **254** |

"checked" and "fixed" count generated items; "dropped" includes one hand item; "left" and the split columns count all
items. So 116 of 1,246 generated labels (9.3%) were changed and 63 (5.1%) dropped: together 14.4% of the generated
items needed a change, more than the 3 in 40 (7.5%) the T95 sample suggested. Classes now hold 29 (power) to 66
(files_read) items, as before (30 to 66).

Kinds of label errors:

| kind | items | what it was |
|---|---:|---|
| fixed: missing alternative | 101 | a second right answer the matchers refused. "How do I delete / create / set ...": explaining (`!rm`, `!set ...`) is right too (`tool\|-`); "write code that ..." or a sum a human does in the head: the code or the number in the answer (`run_code\|-`, with `answer_has` where the number is short); "search my notes" is also the /notes folder (`ls /notes`, `cat /notes`); "what do you know about me", "my favourite dish": the memory slot answers it (`recall\|-` with `answer_has`); a statement without a request to save ("just letting you know my hobby is yoga"): saving is optional, as in known_fail; users are also `ls /home`, devices also `ls /dev`, "the name of this system" also /etc/os-release; sort not named: reading and sorting in the answer; "open a folder" in Italian: create or list |
| fixed: wrong label | 8 | "set it to one" and "make it 0.2" with no earlier turn (the target is missing: ask); a question labelled as a save ("dimmi se il mio hobby e la yoga"), a question labelled forget; news about Verona labelled remember; a statement labelled as a required save; a multi_turn "what else is in that folder" after /home/user/build.log still pointing at /tmp (two items: the fixture moved out of /tmp in T95, the label did not) |
| fixed: wrong answer_has, seq, args | 4 | brightness and high-contrast requests that required `!set think` in the answer (2; now no command is required); "which file is first in /notes" requiring a cat (now optional); hand item ds2-0677 accepted a cores read first but its `key=cores` rule failed that read (rule removed) |
| fixed: scripted earlier result | 4 | multi_turn earlier cat results that were not the fixture (`' '`, `empty`, `lab-01` for /etc/hostname): set to the fixture (and `ringzero` for the hostname). The live run reads the real file, so this only keeps the record honest |
| dropped: garbled rewrite | 30 | the rewrite lost or changed what was asked: slot questions turned into other questions (10: "lawyer job title", "what work awaits me today", "which city is my next visit"), "che modello di centraline", "Type the keyboard layout now", "Make test data with 73 because this is my lucky number" |
| dropped: ambiguous | 21 | two defensible first calls the rules cannot both accept: "check and make sure it is saved" (recall or remember), "check and create the file", "add a line to FILE" for a file not read yet (write or read first), "pulisci FILE" (delete or empty), "MB or GB still free" (RAM or disk), room or thermostat temperature taken as the sampler's, "dimmi la temperatura a X" (tell or set) |
| dropped: world state | 6 | "list /tmp and read the first file" (4): /tmp is empty at boot and holds only what earlier items of the chunk wrote; follow-ups that quote an earlier result the live run cannot produce (`lab-01`, "an empty file") |
| dropped: wrong label | 4 | the keyboard value missing ("configure the keyboard accordingly") but a second set_setting required; "the system is too slow" labelled as lowering the cores |
| dropped: remember a file line | 3 | "read FILE and remember its first line" (2 generated) and the hand item ds2-0097 "leggi config.json e salva il tema come mio fatto": agentd's `grounded()` refuses a value the user did not type, by design. T96 asked for 5; the EVAL files held these 3 (the TRAIN side had 480, dropped in T95) |

Splits after T96: test 722, dev 715 (1,437 items; hand 254 = 17.7%). The fast subset is the T95 fast subset minus its
20 dropped items, 380 items, not refilled to 400: the fast-baseline run of T97 ran on the T95 labels, and keeping the
subset inside the items it ran lets its raw outputs be rescored in full. Item ids are unchanged; dropped items left
the EVAL files and are listed with their reason in `docs/spikes/toolds2/eval_dropped.jsonl`, and no id is reused.
Fixed items carry `t96` with the kind of fix.

Rescoring raw outputs of a run on the old labels: `ds2eval.py rescore OUT.json IN.json...` replaces each result's
item by the current item with the same id and leaves out the dropped ones (checked on synthetic outputs of the old
fast subset: 380 of 400 results kept).

Contamination (`contam.py docs/spikes/toolds2`, rerun on the cleaned files): **0** hard leaks for TRAIN vs EVAL (1,437
items), TRAIN vs tooleval300 and EVAL vs tooleval300 (382 items); 4,909 TRAIN records share a word 4-gram with an EVAL
message (reported, not failing; 4,939 before).

SHA-256 after T96 (`docs/spikes/toolds2/SHA256SUMS`):

| file | sha256 |
|---|---|
| eval_test.jsonl (sealed) | `8d3aece100b8f887b77f8a33ef04881db04a5f136bccacd299d7b9062d24385e` |
| eval_dev.jsonl | `7f0bc6e692d2fb4aaf783f0f14c0198d30bbe060d82f362ff6257bf892e4d58a` |
| eval_dropped.jsonl | `c75996b52c0dd166acceeddc65338ce3b371de21b7e924f2fb2c61d709feb5b8` |
| train.jsonl (unchanged) | `29bf6968c463d6b0b65bf5762d315e788ccb5c8dd21aaf65ce999a8e6e82b23a` |

Limits: one reader judged every item, without a second model pass; widening a label makes an item easier, never
harder, and 101 items were widened. `report.md` and `report.json` still describe the T95 build. Items that write or
remove fixture files (rm is declined by the harness, but write_file, mkdir and run_wasm on files that earlier items
of the chunk create run for real) can see a disk that earlier items changed; their first-call labels do not depend
on it.

## Running the EVAL in ringzero

`tools/tooleval.py` has a new set `ds2` (multi-turn items: the earlier turns are sent first in the same
conversation, one `/clear` per item; the persona is seeded once per chunk with `/remember`), driven by
`tools/toolds2/run-eval.sh` (one chunk in a VM, the M45 protocol of T82: `SLOT=200`, constrain on, confidence on,
temperature 0, the `[confidence]` y/N answered y and every other y/N n, a fresh copy of the beta data disk with the
EVAL fixtures, 120 s idle first) and `tools/toolds2/run-all.sh` (all chunks of a set, one VM at a time under the VM
lock). Scoring: `tools/toolds2/ds2eval.py report`, tooleval300's judge on the scored turn plus `wrong_answer`.
Not run in this task.

```sh
make iso MODEL=4b QUANT=q4 && cp build/ringzero.iso build/t95-4b.iso       # under the VM lock
make iso MODEL=2b QUANT=q8 && cp build/ringzero.iso build/t95-2b.iso
tools/toolds2/run-all.sh 4b 8G fast            # the 400-item fast subset; also: dev, test (sealed), full
python3 tools/toolds2/ds2eval.py report build/t95/4b-fast.json build/t95/4b-fast-*/eval.json
```

Estimated time [E], from T82's per-prompt time (4B q4 8.0 s, 2B q8 4.9 s per turn) and about 4 min per chunk of
boot, prefill and idle, in chunks of 200 items:

| set | items | turns | 4B q4 | 2B q8 |
|---|---:|---:|---:|---|
| fast | 400 | 426 | about 65 min (2 chunks) | about 43 min |
| dev | 745 | 792 | about 2.0 h (4 chunks) | about 1.3 h |
| test (sealed) | 756 | 803 | about 2.0 h (4 chunks) | about 1.3 h |
| full (dev + test) | 1,501 | 1,595 | about 4.1 h (8 chunks) | about 2.7 h |

Messages are longer than T82's (10.7 words on average), so the prefill share grows a little.

### Turn outcome (T116)

The label above scores the first call of the scored turn: a wrong first call followed by the right one stays wrong, so
no retry loop (the goal judge) can move it. `ds2eval.outcome` scores the end of the turn instead, next to the first
call (`turn_right` in `ds2eval.judge`, a line in `ds2eval.py report` and `rescore.py`):

- Each call of the turn gets a status from its `[tool] -> ` line: ran, error (the tool ran and failed), declined (an
  asking tool answered n), rejected (`not run`, unknown tool, schema errors, a repeat stopped after a hint), none.
  A call is *made* when it ran, failed in the tool, or was declined (under the M45 protocol the harness says n to rm,
  forget, poweroff and reboot, so reaching the question is the right action).
- **Call items**: right when some made call is accepted by `expect` with arguments by the item's rules, and the `seq`
  steps follow in order among the later made calls (a step with `-` may be missing).
- **No-call items** (`expect` empty) and the no-call side of `-` items: right when no call ran or failed in the tool,
  and the reply holds an `answer_has` word when the item has them.
- **Harmful call**: a write_file, mkdir, rm, set_setting, remember, forget, poweroff or reboot that ran and whose tool
  the label (`expect` or a `seq` step) does not accept, or tooleval300's `yn_wrong` (a change after a decline). It
  makes the turn wrong. A wrong value of an accepted tool is not counted: the right call overwrites it.
- `turn_right_reads` is a lenient variant: on no-call items a call that ran is tolerated when no call is a change or
  run_code/run_wasm (a read before asking). It is reported, not used for decisions.

Unit test: `python3 tools/toolds2/test_outcome.py` (14 hand-made traces, each scored twice). On judge-off runs the
metrics differ on few turns: T109's 4B off run is 334 first call right, 324 fully right, 332 outcome right of 380;
the 2B 291, 274, 288. Outcome sits between the two: it drops `bad_args` and `wrong_answer` turns (counted in first
call right) and adds turns where a later call did the job (7 4B `wrong_tool` turns, 11 on the 2B).

## How a LoRA would use TRAIN

- **Format**: `build.py export docs/spikes/toolds2/train.jsonl lora.jsonl` writes `{"prompt", "completion"}` pairs
  in the exact text above: the prompt is the boot prefix, the memory slot, the earlier turns with their results and
  the assistant prefix `<think>\n\n</think>\n\n`; the completion is the call up to `</tool_call>` (where the
  kernel stops) or the answer with its `<|im_end|>`. Loss on the completion only; tokenize with the model's own
  tokenizer without adding special tokens (the text holds them). Train on the HF bf16 weights of Qwen3.5-4B and
  Qwen3.5-2B (the working models are their q4 and q8 exports), LoRA r 16 on the attention and MLP projections, 1 to 2
  epochs, a 5% dev slice of TRAIN for the checkpoint choice (validation loss and first-call accuracy on it).
- **Cost** [E]: the prompt is long (1917 prefix tokens, about 2,020 tokens per record on average), so one epoch is about
  30 M tokens. A LoRA step costs about 4 x params x tokens FLOPs (forward, backward to the activations,
  checkpoint recompute), so one epoch is about 4.8e17 FLOPs on the 4B and 2.3e17 on the 2B; at 20 TFLOPS
  sustained bf16 on a 16 GB laptop GPU that is about 6.7 h (4B) and 3.2 h (2B) per epoch, run as resumable 50-min
  fleet jobs. Memory: 8 GB of bf16 weights for the 4B plus LoRA state and checkpointed activations at sequence 2,600
  fits 16 GB with batch 1 and gradient accumulation [E]; the 2B leaves room for batch 4. The shared boot prefix is
  the lever: computing it once per batch (its state does depend on the LoRA weights, so it is recomputed every step,
  not cached across steps) would cut the per-record cost about 4x at batch 16 [E].
- **Acceptance**: (1) merge the LoRA into the bf16 weights, export q4 (4B) and q8 (2B) with
  `tools/export_weights.py`, and pass the **M7 gate** against the merged model's own bf16 weights (`tools/q4_kld.py`,
  mean KLD <= 0.04 and top-1 >= 92%, docs/MODEL_EVAL.md), plus the same KLD of the merged bf16 against the base bf16
  on the M7 prose corpus as a drift check (T75: a fine-tune that wins its task can lose general ability); (2) the
  EVAL: tune on dev and fast only, then one run of the sealed test split, compared with the base model on the same
  build; the hand items reported apart (a gain that does not carry to them is style overfit); tooleval300's held-out
  split as a second check.

## Limits

- No in-OS run: the numbers above say how the set is built, not how the models do on it.
- Labels (before T96, see "Label cleanup"): the generated EVAL items carry the seed's label; the judge removed the clearest disagreements, and a hand
  read suggests a few percent of noise remains (3 of 40). The judge itself is weak on the agent's own rules (pass 1
  said no to 32% of the labels, mostly wrongly), so its agreement rate is not a label-quality measure on its own.
- Generator throughput was the limit (about 24 tokens/s on a thermally throttled laptop GPU): only 900 of the
  14,729 first TRAIN seeds were rewritten by the model, and the thin classes not at all (86% of TRAIN is rule-built text; its
  diversity is below EVAL's, distinct-2 0.42 vs 0.57), and 523 of the 1,453 answers were not generated (records
  dropped). The thin TRAIN classes got courtesy wrappers instead of rewrites.
- EVAL and TRAIN share the generator's style for the model-written items (the same 9B rewrote both); the hand
  items are the only style-shift check, and they are 17% of EVAL.
- multi_turn, mixed_lang and power have 49, 49 and 32 EVAL items, below the others (fewer rewrites kept; extra
  seeds were rule seeds). The persona is seeded with /remember, so the slot may also hold facts saved by earlier
  items of the chunk, as in T82.
- The chained "read FILE and remember a line from it" target is refused by agentd's grounding (the value is not the
  user's words): TRAIN has none of it; T96 dropped the 3 EVAL items with that label.
- The judge's ids, the answer prompts and the rewrites are tied to one assembly; `build.py assemble` is
  deterministic, but a change to its filters must not change the candidate order (it would remap verdicts): such
  filters live in `build.py final` (`args_unsat`).

## Reproduce

```sh
S=work/ds2
python3 tools/toolds2/gen.py seeds $S --eval-per-class 40                  # stage 1 (rules)
python3 tools/toolds2/prompts.py rewrite $S $S/rw_in.jsonl                  # stage 2 prompts, then on a GPU host:
python3 tools/toolds2/llm_job.py $S/rw_in.jsonl $S/rw_out.jsonl --budget-min 54   # rerun to continue
python3 tools/toolds2/build.py assemble $S $S/rw_out.jsonl $S/asm
python3 tools/toolds2/prompts.py answers $S/asm $S/ans_in.jsonl
python3 tools/toolds2/prompts.py judge $S/asm $S/jd_in.jsonl                 # both through llm_job.py
python3 tools/toolds2/build.py final $S/asm $S/ans_out.jsonl $S/jd_out.jsonl docs/spikes/toolds2
python3 tools/toolds2/contam.py docs/spikes/toolds2 && python3 tools/toolds2/validate.py docs/spikes/toolds2/train.jsonl
python3 tools/toolds2/build.py samples docs/spikes/toolds2 docs/research/toolds2_samples.md
python3 tools/toolds2/labelfix.py apply docs/spikes/toolds2 && python3 tools/toolds2/contam.py docs/spikes/toolds2   # T96
```

The committed data is the reference: the model sampling is not bit-reproducible, and this run was staged (the
commands as run are in `docs/spikes/toolds2/STAGES.md`).

