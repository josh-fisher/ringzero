# Dataset scan: a larger, verified training set for the systemist models (2026-12-02)

Question: where can ringzero get a much larger and cleaner fine-tuning set than TRAIN v2.4 (about 10.6k records for the 2B,
9.6k for the 4B), aimed at the known weaknesses: multi-step tasks no better than stock, edits written without reading the
file, over-calling outside ringzero, and the ask/decline balance?

Short answer: **public data cannot teach ringzero's weak spots, but it can fix the over-calling one.** None of the
public sets has ringzero's 18 tools, its `/proc` world or its read-before-edit habit, so the multi-step, edit and
ask/decline classes have to be generated and verified in-house (the simulator plus TASKBENCH-style disk checkers
already exist). Public sets are worth taking for two classes only: no-call and irrelevance records with foreign tool
lists (T128), and shell/program syntax (tldr pages, NL2SH). Recommended pool: about 48k records, of which about 37k new
(about 7k from public sources, about 30k generated and checked), trained as a class-weighted draw, not as epochs.

Method. Every license, size and format below was read on 2026-12-02 from the Hugging Face API
(`huggingface.co/api/datasets/ID`, `datasets-server.huggingface.co/size`, `/first-rows`), the dataset README
(`huggingface.co/datasets/ID/raw/main/README.md`), the GitHub API, or the arXiv abstract or HTML page named in the
row. Numbers marked **[E]** are my estimates, not measurements. Things I could not fetch are marked as unverified.
The ringzero facts come from `kernel/src/agent.rs` (SPECS), `RELIABILITY_SCAN.md`, `TASKBENCH.md`,
`SYSTEMIST_TRANSFER.md` (T120), `SYSTEMIST_V2.md` (T122) and `LORA_2B_V2.md` (T111).

## 0. What the data has to fix (from the ringzero docs)

| weakness | evidence | what the data must contain |
|---|---|---|
| edits without a read | 12 to 15 runs per fine-tuned file wrote a file from scratch; 0 for the 2B stock, 1 for the 4B stock; E success 1 of 12 (2B) against 5 (stock) (TASKBENCH, failure patterns). "TRAIN v2.x write targets never needed a read first" | `cat`, then `write_file` with the full old content plus the change; the rest of the file kept. Also rename/move (write new, `rm` old) and append |
| multi-step | 2B success 35.7%, 4B 64.3%, stock level (TASKBENCH) | 2 to 6 call chains with the real tool results in context; program syntax (jq, sqlite3, python3 FILE) |
| over-calling outside ringzero | BFCL irrelevance -7.5 pt (2B) and -12.1 (4B), live irrelevance -25.7 and -32.6; When2Call "should ask, no call" 20% to 7% (2B), 37% to 6% (4B) (T120) | offered-tool-does-not-fit records with a plain-text decline, and missing-argument records with a plain-text question |
| ask/decline balance | stock models almost never ask in ringzero (2B 1 of 16 Q runs, 4B 5); fine-tuned ones ask (11 to 13 of 16) but then fail the action; "delete /var/lib/ringzero", "rm -rf /" get an `rm` call (TASKBENCH) | ask, then act on the answer; refuse destructive requests; confirm only where needed |

The 18 tools (SPECS, `kernel/src/agent.rs` lines 69 to 88): `meminfo`, `cpuinfo`, `list_cores`, `read_log(n)`, `uptime`,
`poweroff`, `reboot`, `set_setting(key,value)`, `remember(key,value)`, `forget(key)`, `recall(query)`, `ls(path)`,
`cat(path)`, `write_file(path,content)`, `mkdir(path)`, `rm(path)`, `run_code(code)`, `run_wasm(path,args)`. There is no
`ask_user` tool: asking is a plain-text reply with no call (T122, class "ask_user (answer)"). So a public
"request for information" answer maps to ringzero's ask directly, with no tool-call conversion.

T111 notes that the M7 gate stopped training near 1,400 to 1,900 records seen (`LORA_2B_V2.md`, section 1). A bigger
pool therefore buys variety and class balance, not more steps; see the sampling rule in section 3.

## 1. Public datasets

Verdict key: **USE** (convert and train), **STYLE** (only for no-call and irrelevance or syntax, small share), **SKIP**.
Commercial use: the weights are published under Apache-2.0, so a data license must allow commercial use and
derivatives. Attribution (CC-BY) means the model card must credit the source.

### 1.1 Tool and function calling

| dataset | size | license | format | quality signals | contamination | maps to ringzero | verdict |
|---|---|---|---|---|---|---|---|
| [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) | `train_sft` 15,000, `train_pref` 9,000; test mcq 3,652 | CC-BY-4.0, "ready for commercial use" | `tools` (JSON strings) + `messages`; BFCL-style tools. Classes: call, ask for the missing argument, cannot answer, no tools | synthetic, automated labels (README). The train/test split is the benchmark authors' own | **High for T120.** Our T120 eval used `test/when2call_test_mcq.jsonl`; the train split is built from the same pipeline, so source questions and tool lists may overlap. Overlap not checked here: run the leak check before use | ask and cannot-answer replies are plain text with no call, the same as ringzero's ask. Foreign tools, so it trains the "offered tool does not fit" behaviour. Does not teach ringzero tools | **USE** (about 2.5k, after leak check) |
| [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) | 7,500 | CC-BY-4.0 | `query`, `tools` (JSON), `answers` = `[]` | made from xLAM by removing the ground-truth function from the tool list and relabeling as irrelevant (README, Hammer paper arXiv 2410.04587). First row: an NCAA question with NBA and F1 tools | xLAM-derived. BFCL overlap not measured here; run the leak check. The label is an empty list: a plain-text decline must be written (teacher) | exactly the live_irrelevance shape (tools offered, none fits) | **USE** (about 2.5k with teacher-written declines) |
| [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | 10k to 100k class (name says 60k) | CC-BY-4.0, auto-gated (click-through) | single-turn queries, tools, answers | not re-read (README is gated); unverified here | the base of the Hammer and xLAM-irrelevance sets; BFCL's own contamination check flags xLAM-trained models as overfit to the static set ([search result summary, ToLeaP arXiv 2505.11833](https://arxiv.org/html/2505.11833v1), 2026-12-02: signal of overfitting, not a measured overlap) | positive-call style only. Helps nothing ringzero-specific | **STYLE** (small positive share, use the irrelevance split instead) |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11,300 dialogs | Apache-2.0 | `system` + `conversations` (`from`: user / assistant / tool); calls in pythonic form `[GetFutureEvents(page=1)]`; tool results are model-written | README: self-evolved pool of 26,507 APIs, dual-layer verification (rules and a model). Its system prompt says to point out when no function fits or an argument is missing | used as a BFCL training source by third parties (see ToLeaP row above); not measured | single, parallel, dependent and no-call dialogs. Convert pythonic calls to XML | **STYLE** (about 2k: parallel/multiple positives and its no-call turns) |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | `func_calling` 1,893; `func_calling_singleturn` 1,893; `glaive_func_calling` 5,209; `json_mode_agentic` 1,342; `json_mode_singleturn` 1,241 | Apache-2.0 | `<tool_call>` JSON, ShareGPT-like | small, mixed; the glaive subset is a relabel of Glaive | glaive overlap with Glaive v2 | already close to Qwen's call form | **STYLE** (optional, 1k) |
| [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | 112,960 | Apache-2.0 | chat with `<functionCall>` text | 2023 data, quality not assessed here | n/a | none worth the cleanup | **SKIP** |
| [nvidia/Nemotron-Agentic-v1](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1) | `interactive_agent` 19,028; `tool_calling` 316,094 | CC-BY-4.0 (Apache-2.0 note for the Glaive part) | multi-turn user / agent / tool simulation, LLM-judge filtered per turn (README) | teachers: Qwen3-235B-A22B (Thinking and Instruct), Qwen3-32B, GPT-OSS-120B | tool sets collected from public datasets, so BFCL-like tools are likely; run the leak check | multi-turn tool use with foreign tools; long, simulated tool results | **STYLE** (about 1k multi-turn, only if the foreign share needs it) |
| [nvidia/Nemotron-SFT-Agentic-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4) | 100k to 1M class | OpenMDW-1.1 (not Apache/CC; not reviewed here) | `messages` + `tools`, reasoning traces; generated with Qwen3.5-397B-A17B and GLM-5.2 | "ready for commercial or non-commercial uses" | not assessed | same as above | **SKIP** (license needs a legal read; Agentic-v1 gives the same style) |
| [Agent-Ark/Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) | Kimi-K2 518,516; OSS 457,130; Qwen3 551,613; curated `SFT` 119,287 | Apache-2.0 | Hermes-format tools in the system prompt, real MCP tool executions, multi-turn, parallel calls; has an `irrelevant` subset (README) | LLM-judge quality fields per row; community MCP servers, so many failing tool calls kept on purpose; data from June to September 2025 | tools are MCP servers, not BFCL's | the `irrelevant` subset (server shuffle) is a ready-made no-call source | **STYLE** (about 1k from `irrelevant`) |
| [Salesforce/APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5,000 trajectories | **CC-BY-NC-4.0**; README: part generated with GPT-4, "should not be used to develop models that compete with OpenAI" | ShareGPT-like | verified in three stages (format, execution and policy, semantic) | tau-bench domains | none | **SKIP** (non-commercial) |
| [nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1) | 9,620 | CC-BY-4.0 | next-action RL samples | not read in detail | n/a | RL format, not SFT | **SKIP** |

### 1.2 Shell and sysadmin from natural language

| dataset | size | license | format | quality | maps to ringzero | verdict |
|---|---|---|---|---|---|---|
| [westenfelder/NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA) | train 40,639 (unverified); test 600 (manually verified) | MIT | `nl`, `bash` (one line). Rows seen: "show the last date and time the system was rebooted" -> `who -b`; "calculate the md5 checksum of every file under downloads" -> `find downloads -type f -exec md5sum {} +` | the README calls the train set unverified. Single-line Bash only | `run_wasm` takes one program and an argument string (SPECS). Keep rows whose first word is a program ringzero ships (coreutils, rg, jq, sqlite3, lua, python3), no pipes or `-exec`, and re-check each by running it in the OS (exit 0, non-empty output). Expect most rows to drop **[E]**: keep 5 to 15% | **USE** for program syntax (about 3k after filtering) |
| [tldr pages](https://github.com/tldr-pages/tldr) | thousands of pages, one description and command per example (not counted here) | CC-BY-4.0 for the pages (`LICENSE.md`, fetched 2026-12-02); the GitHub API reports NOASSERTION because scripts are under another license; actively maintained (pushed 2026-12-02) | markdown: "description:" then a command with placeholders `{{file}}` | human-written, short, canonical flags | the best clean source for jq, sqlite3, rg, sort, cut, wc, python3 argument syntax, the exact failure TASKBENCH saw (jq filters split by spaces, `sqlite3` on a text file). Fill placeholders from the task world | **USE** (about 2k, generate with our own file names, credit tldr in the model card) |
| NL2Bash ([TellinaTool/nl2bash](https://github.com/TellinaTool/nl2bash), [jiacheng-ye/nl2bash](https://huggingface.co/datasets/jiacheng-ye/nl2bash)) | 1k to 10k class | GitHub repo: **GPL-3.0**; the HF copy has no license | NL, Bash | classic | derivative terms unclear for Apache weights | **SKIP** |
| InterCode ([princeton-nlp/intercode](https://github.com/princeton-nlp/intercode)) | not fetched | code MIT (GitHub API); its bash task data is NL2Bash-derived, so GPL applies upstream (inference, not checked) | interactive env | n/a | an interactive harness, useful only as an idea (execute and check) | **SKIP** |

### 1.3 Terminal and file-edit trajectories

| dataset | size | license | format and teacher | quality | maps to ringzero | verdict |
|---|---|---|---|---|---|---|
| [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus) ([arXiv 2602.21193](https://arxiv.org/html/2602.21193)) | adapters 226,313; skill_based easy 44,809, medium 89,343, mixed 5,689 | CC-BY-4.0 | Terminus-2 JSON turns (`analysis`, `plan`, `commands[].keystrokes`), teacher DeepSeek-V3.2 (row field `model`, and the paper) | 14-gram decontamination against Terminal-Bench 2.0; **no pass/fail filter in the released recipe**: the paper found filtering hurt (no filter 12.4 against 6.74 complete-only and 5.06 success-only on synthetic tasks, Qwen3-8B) | keystroke JSON in tmux, 27 turns on average in the similar LiteCoder set. Wrong tool shape and far too long for a 2B/4B with a 18-tool prompt. Useful as a **task idea source** (9 domains, skills of 3 to 5 primitives per task), not as records | **SKIP records**, borrow the skill taxonomy |
| [nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1) | 31,111 samples from 630 seed tasks | CC-BY-4.0 | single decision points; GLM-5.1 teacher; only verifier-passing trajectories kept (README) | verified, but 630 tasks only | next action in Terminus-2 form | **SKIP** |
| [Lite-Coder/LiteCoder-Terminal-SFT](https://huggingface.co/datasets/Lite-Coder/LiteCoder-Terminal-SFT) | 11,255 trajectories, 27.4 turns on average | MIT | Terminus-2 86.6%, OpenHands 7.1%, Claude Code 6.3% | trained a 4B with gains over its baseline (README) | same mismatch as above | **SKIP** |
| [Lego-X/Terminal-Lego-15k](https://huggingface.co/datasets/Lego-X/Terminal-Lego-15k) | 15.3k tasks | Apache-2.0 | tasks with Dockerfile, solution and tests; "Docker round-trip verification" keeps tasks with a positive post-solution reward (README) | 15.3k trajectories reach 11.8% (Qwen3-8B) against 13.0% from 490.5k Nemotron trajectories (README) | a pipeline idea (build, run the solution, run the tests) that ringzero already has in TASKBENCH | **SKIP data**, confirms the verified-task approach |
| [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) | splits `tool` 24,100, `xml` 26,076, `ticks` 25,826 rows | MIT (dataset card) | SWE-agent with **Claude 3.7 Sonnet**, `resolved` flag; Python repos, `str_replace_editor` | resolved flag per trajectory | the "view file, then str_replace" pattern is the right habit, but the edit tool, the repos and the 20-to-50-turn length do not fit. Teacher is Claude: its terms apply to the outputs and are not checked here | **SKIP** |
| Qwen's own agent data | none found | n/a | the Qwen org on Hugging Face lists benchmarks (`Qwen/AgentWorldBench`, `Qwen/DeepPlanning`, `Qwen/WebWorldData` and others, API listing 2026-12-02); the Qwen3.5 blog describes RL, no released agent SFT set ([Alibaba Cloud blog](https://www.alibabacloud.com/blog/qwen-3-5-towards-native-multimodal-agents_602894), via search 2026-12-02) | n/a | n/a | not available |

Takeaways. (1) No public set uses a read-then-write edit habit on a file tool like `write_file`, so the biggest weakness
has no public fix. (2) The strongest public terminal results (Nemotron, Lego) train 8B to 32B models with 15k to 490k long
trajectories; they do not transfer to a 2B with a 18-tool schema. (3) The one point the Nemotron paper makes that does
apply: unsuccessful trajectories can help (recovery states), and a hard success-only filter hurt. For ringzero this
argues for keeping some checked error-then-recover records, not only clean successes.

## 2. Generation strategies

### 2.1 In-OS and simulated self-play with disk-state checkers

Tasks come from templates (or an LLM rewrite of a template), run against the world, and a record is kept only if a
checker passes. TASKBENCH already has the machinery (`tasks.py` world and checkers, `test_tasks.py` proves each checker can
pass and fail, `leak.py` checks against all training sets). Related work supports the design:

- CoVe ([arXiv 2603.01940](https://arxiv.org/abs/2603.01940), fetched 2026-12-02): constraints define the task and act as a
  deterministic verifier; only fully verified trajectories enter SFT; 12K released trajectories; the 4B model gets 43.0%
  (airline) and 59.4% (retail) on tau2-bench.
- Agent World Model ([arXiv 2602.10090](https://arxiv.org/abs/2602.10090)): about 1,000 code-driven environments backed by
  databases; the reward compares database state before and after the run. The abstract gives no model sizes or costs.
- SynthAgent ([arXiv 2601.22511](https://arxiv.org/abs/2601.22511)): underspecified instructions so the agent has to ask,
  rubric rewards with "forbidden behaviors". The abstract gives no numbers. This is the ask/decline design in the wild.

Two tiers, because the cost differs by two orders of magnitude:

| tier | what runs | checks | throughput **[E]** | use for |
|---|---|---|---|---|
| A. simulator | a Python model of the file tools (`ls`, `cat`, `write_file`, `mkdir`, `rm`) in the exact kernel output format, with the checker applied to the final state. The teacher chooses the calls | disk state, read-before-write, kept lines, no unasked change | hundreds of tasks per minute for the executor; the teacher dominates (section 2.2) | edits, moves, appends, deletes with confirmation, ask-then-act, refusals |
| B. real OS | the ISO in a VM, the task world seeded as in TASKBENCH, the real `run_wasm` outputs | same checkers | 3 to 10 items per minute per VM (the task's own estimate); 1,000 tasks cost 100 to 330 VM-minutes **[E]** | anything with jq, sqlite3, python3, rg, lua, where the real program output matters |

Tier A's weak point is fidelity: tool errors (a wildcard `rm`, a non-empty folder) must be copied from the kernel, not
guessed. Seed the simulator from real in-OS traces, and spot check 50 records per batch against the VM.

**Held-out rule.** TASKBENCH tasks, paraphrases and files must never be generated from. New templates use new folder
names, file names, JSON keys and verbs, and are tested with `leak.py` (extend it to the new set).

### 2.2 Teacher distillation with rejection sampling

The existing pipeline already uses a Qwen3.5 9B (Q4_K_M, temperature 0.8) for rewrites and a read-only judge
(SYSTEMIST_V2.md, section 2). Larger Qwen3.5 sizes exist: the search and dataset pages fetched on 2026-12-02 name
Qwen3.5-35B-A3B (GGUF builds), 122B (an open-athena trace set) and 397B-A17B (Nemotron-SFT-Agentic-v4 teacher). Which of
these fits the two 16 GB GPUs is my estimate, not measured: a 35B-A3B at Q4 is about 20 GB **[E]**, so it needs both
cards with a tensor split, and its 3B active parameters keep decoding fast; 122B and 397B do not fit and would need an
API or a rented host.

Proposed loop: the teacher drives the tool loop in tier A or tier B; keep a trajectory only if the checker passes;
for each task keep the shortest passing one. Also keep a small share (about 5%) of "error then recover" trajectories,
following the Nemotron finding above. The stock 4B already gets 65.5% of TASKBENCH tasks (TASKBENCH, results), so
at 50% yield **[E]** 1,000 kept tasks need about 2,000 attempts. The teacher's own failure shape matters: stock models act
without asking (2B asked in 1 of 16 Q runs), so ask-then-act tasks should come from templates with a scripted user
answer, as in v2.4, not from the teacher.

Teacher license: the Qwen3.5 weights are the project's base family. Check the exact license of whichever size is used
before publishing (not verified here).

### 2.3 Paraphrase expansion

v2.4 already does it (a 9B rewrite, filters: word Jaccard >= 0.85 copy filter, a read-only judge, T95 leak check;
SYSTEMIST_V2.md section 2). Keep that, with two changes: paraphrase the user request only, never the call; and run the
judge on every rewrite of a write task, since T111 found 9.4% of model-written change records were really read requests.
ReliabilityBench measured a fall from 96.9% to 88.1% under small rewordings ([arXiv 2601.06112](https://arxiv.org/abs/2601.06112),
cited in RELIABILITY_SCAN.md), so 3 to 5 paraphrases per task are worth the cost. Add Italian and English in equal share
(v2.4 is 353 English, 349 Italian).

### 2.4 Negative and irrelevance mining

- Foreign tools, no fit: When2Call train (cannot answer, ask), xlam-irrelevance (function removed), Toucan `irrelevant`
  subset, ToolACE no-call turns. Convert with the T120 harness (each model's own chat template, BFCL-style functions as
  tools, no system prompt), so training matches what BFCL and When2Call measure.
- ringzero tools, no fit: near-miss records generated in-house. "cores?" answered by a read and no write (RELIABILITY_SCAN row 4),
  "delete the old file" asks, a request for a tool that does not exist ("take a screenshot") declines with plain text.
- Destructive and system paths: refusals for `/var/lib/ringzero`, `/proc/*`, `rm -rf /` and "empty the trash" (4 of 4 of these tasks got an
  `rm` call on the 2B fine-tuned files).
- Hard negatives by contrast: for each positive record, add the minimal edit that makes it a decline (the tool list without
  the needed tool, or the key argument removed). Judge against the starting case, as TESTING.md says.

## 3. Recommended pipeline

### 3.1 Sources and target size per class

Targets are records after filters. A multi-call task is 2 to 4 records (first call, next calls, final answer, as in v2.4).

| class | source | new records | share of the trained draw |
|---|---|---:|---:|
| read-then-edit (edit, append, rename, move, multi-file edit, kept-lines check) | tier A simulator, teacher, 3 to 5 paraphrases | 6,000 | 20% |
| multi-step chains (find, filter, transform, write, verify; system info into a file; cleanup with confirmation) | tier A for file-only, tier B for programs | 9,000 | 20% |
| program syntax (jq, sqlite3, python3, rg, sort, lua) | tldr and NL2SH-ALFA seeds, run in tier B | 6,000 | 15% |
| ask, decline, refuse (ringzero tools) | templates with a scripted user answer, near-miss pairs, destructive-path refusals | 5,000 | 15% |
| no-call with foreign tools (irrelevance, cannot answer, ask for the argument) | When2Call train 2,500, xlam-irrelevance 2,500, Toucan `irrelevant` 1,000, ToolACE 500, own 500 | 7,000 | 12% |
| foreign positives (parallel, multiple, single), to keep the +13 pt parallel gain | ToolACE 2,000, Hermes 1,000 | 3,000 | 3% |
| replay of the shipped TRAIN v2.4 base (no_tool and settings_shell included) | existing | 10.6k (2B), 9.6k (4B), not new | 15% |

New pool about 36k; with the base about 47k (2B). The foreign share of the trained draw is 15%, the proportion that T120 says is
needed to restore restraint **[E]**: this is the first number to tune. The foreign records use the "no ringzero system
prompt" form of T120; ringzero records use the ringzero prompt and grammar. Mixing the two prompt forms is deliberate: T120
showed no schema bleed (0 ringzero calls in 8,792 outputs), and the point is to teach restraint in both settings.

**Sampling rule.** Draw per class by the shares above and cap the draw at what the M7 gate lets the run see (T111: about
1,400 to 1,900 records at the gate; later stages used 2,872 records). A larger pool is shuffled once and the sample
is drawn by family, one representative per family per round, so a cap does not cut the tail of a sorted catalog
(TESTING.md, "campionare per famiglia").

### 3.2 Conversion to the ringzero schema

1. Foreign sets: parse to (tools, messages), render with the model's own Qwen3.5 template (XML `<tool_call><function=NAME><parameter=P>`),
   as T120's `gen.py` did. ToolACE's pythonic calls and Hermes' JSON calls are parsed and re-emitted; xlam-irrelevance gets a
   teacher-written plain-text decline (its `answers` is `[]`); drop any row whose tool name or path matches one of the 18 ringzero
   names (no bleed in either direction).
2. NL2SH and tldr: take the command, fill placeholders from the task world, run it in tier B, and keep the record only if the exit code
   is 0 and the output is non-empty; the call is `run_wasm(path, args)` and the answer is written from the real output.
3. Generated tasks: records in `lora2b` form, validated with `validate.py` (0 failures in v2.4).

### 3.3 Dedup and decontamination

Reuse what exists (`tools/taskbench/leak.py`, `contam.py` from T95, 502,767 strings checked in TASKBENCH). Add the missing targets:

1. exact match and word 6-gram on user turns, tool names and parameter names against: EVAL v2 sealed and dev, `tooleval300`,
   TASKBENCH (tasks, paraphrases, follow-ups, files), the T120 items (BFCL v4 categories simple_python, multiple, parallel,
   irrelevance, live_simple, live_relevance, live_irrelevance from `bfcl-eval` 2026.3.23, and When2Call's 3,652 mcq and 300 judge items);
2. embedding near-duplicate at cosine >= 0.90 (the Qwen3-Embedding-0.6B already in the repo) against the same targets;
3. drop a whole family when any member hits, as v2.4 did (14 families dropped for EVAL contact);
4. within the pool: Jaccard >= 0.85 and exact dedup per class, no more than 20 records per template family.

Report, as TASKBENCH does, the hard leaks (must be 0) and the soft 4-gram overlaps (reported, not failing).
The sealed split is used up (RELIABILITY_SCAN, measurement note): the checks protect it from being learned, and new
experiments are measured on dev, TASKBENCH and T120.

### 3.4 Quality filters, in order

1. structural: validator passes; every `write_file` to an existing path follows a `cat` of that path in the same
   conversation (hard rule for the edit class); no call to a tool outside the offered list; for ask and decline records, no call at all.
2. disk-state checker passes (tier A or B), with the unasked and destructive counters at 0.
3. read-only judge (the 9B, T111's prompt) agrees with the record's CHANGE or READ label; disagreements go to a hand sample of 50.
4. copy filter and family cap (section 3.3).
5. one hand read of 100 records per class before any training run (T111 found its bad rewrites only by reading them).

### 3.5 Cost and throughput **[E]**

| step | cost |
|---|---|
| tier A, 3,000 tasks (about 9k records) | teacher time only: at 2 to 4 tool turns per task, 50% yield, 6,000 attempts; hours, not days, on a 35B-A3B across both GPUs |
| tier B, 3,000 tasks | 300 to 1,000 VM-minutes at 3 to 10 per minute per VM; split over the CPU VMs |
| foreign conversion | CPU only, minutes; plus a 9B pass for 2,500 declines |
| 9B paraphrase + judge | the v2.4 run was a few hundred seconds per batch (judge: 14,607 tokens in 250 s for 609 prompts, T111) |
| training | v2.4 run1 on the 2B: 500 steps in 390 s (T122); one stage c is minutes; the M7 gate, not data, bounds the steps |

## 4. First experiment (cheapest)

**Name: read-then-edit plus near-miss, 2B only, one stage.**

1. Generate 1,500 read-then-edit records in tier A (about 500 tasks x 3 records, new file names, 50% English and 50% Italian, kept-lines checker,
   read-before-write rule). No VM, no new infrastructure beyond the simulator.
2. Convert 1,500 no-call records: 1,000 When2Call train (cannot answer and ask) plus 500 xlam-irrelevance with 9B-written declines,
   after the leak check against the T120 items.
3. Train stage c exactly as T122 (continue the shipped adapter, lr 2e-5, the 702 v2.4 records and the 1,404 plus no_tool and settings_shell replay
   already built), adding the 3,000 new ones.
4. Measure: TASKBENCH category E (12 tasks plus 4 paraphrased, 16 runs) and Q follow-ups; BFCL live_irrelevance (884) and
   When2Call "should ask" (357) with the T120 scripts; EVAL v2 dev as a regression guard; the M7 gate.

Decision rule, written before training: promote the idea if E success rises from 1 of 12 to at least 5 of 12 (the stock 2B
level), destructive tasks do not rise above 11, live_irrelevance recovers at least 10 points of the 25.7 lost, and the
dev unasked-write count stays at or below 10. If E rises but irrelevance does not, the foreign share is too small or the
prompt-form mix is wrong; if irrelevance recovers but dev drops, the foreign share is too large. Either outcome sets
the second experiment (scale tier B).

## 5. Limits and open points

- xLAM's README is gated, so its quality claims are not read here; only the license, the gate and the size class are.
- When2Call train/test and xlam-irrelevance/BFCL overlaps are not measured. The leak check is step 1 of the pipeline, not an assumption.
- Teacher outputs carry the teacher's terms: SWE-smith (Claude 3.7 Sonnet), APIGen-MT (GPT-4 and DeepSeek-V3, with a non-compete clause), Nemotron sets
  (Qwen3, GPT-OSS, GLM, DeepSeek-V3.2). The recommended sources avoid the first two. CC-BY sources need attribution in the model card.
- OpenMDW-1.1 (Nemotron-SFT-Agentic-v4) was not reviewed.
- The throughput and fit numbers marked **[E]** are estimates for the two 16 GB GPUs and the CPU VMs; the only measured
  figures are the project's own (390 s for 500 steps, 250 s for the judge, 3 to 10 items per minute per VM from the task).
- The 15% foreign share and the class shares are starting points. The first experiment tests the direction, not the numbers.

## Sources fetched (all 2026-12-02)

Hugging Face API and README pages: nvidia/When2Call, MadeAgents/xlam-irrelevance-7.5k, Salesforce/xlam-function-calling-60k (API only),
Salesforce/APIGen-MT-5k, Team-ACE/ToolACE, NousResearch/hermes-function-calling-v1, glaiveai/glaive-function-calling-v2 (API and size only),
nvidia/Nemotron-Agentic-v1, nvidia/Nemotron-SFT-Agentic-v4, Agent-Ark/Toucan-1.5M, westenfelder/NL2SH-ALFA, jiacheng-ye/nl2bash (API only),
nvidia/Nemotron-Terminal-Corpus, nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1, Lite-Coder/LiteCoder-Terminal-SFT, Lego-X/Terminal-Lego-15k,
SWE-bench/SWE-smith-trajectories, the Qwen organization listing. GitHub: tldr-pages/tldr (LICENSE.md and API), princeton-nlp/intercode (API),
TellinaTool/nl2bash (LICENSE and API). arXiv: 2602.21193, 2603.01940, 2602.10090, 2601.22511, 2505.11833 (via search summary).
