# T120: the systemist fine-tunes outside ringzero (BFCL and When2Call, stock vs systemist, 2B and 4B)

Question: the 0.1.2 systemist LoRAs were trained and measured only on ringzero's own prompt, 18 tools and grammar. Do
they help, hurt, or do nothing on public tool-calling benchmarks with other tools, and do they leak ringzero's
schema?

Short answer: **they help where a call is expected and hurt where none is.** On BFCL the systemist calls better when a
call is right (parallel +13.0 pt at 2B, +6.5 pt at 4B; simple and live simple +1 to +4 pt, not significant) but loses
the ability to refuse: **irrelevance detection falls by 7.5 pt (2B) and 12.1 pt (4B) on BFCL irrelevance and by 25.7
and 32.6 pt on live irrelevance**, where it calls an offered tool that does not fit the request (a weather tool for a
VirusTotal query). Pooled over the 2,198 items, BFCL accuracy drops from 72.4% to 63.5% (2B) and from 82.6% to 69.5%
(4B), because live irrelevance is the largest category. **No schema bleed**: 0 calls to ringzero tool names and 0
ringzero or `/proc`/`/sys` paths in 8,792 BFCL outputs.

When2Call says the same from the other side: the systemist calls the right tool slightly more often (92.5 -> 94.4%,
95.0 -> 97.2%) but **stops asking**: on requests that miss a needed argument it holds back the call in 7% of cases
against 20% (2B) and 37% (4B) for stock, and fills the gap with invented values (`get_current_weather(location="San
Francisco, CA")` for "the current weather?"); on requests no offered tool can serve it holds back in 32% / 40% against
57% / 78%.

This is the risk RELIABILITY_SCAN.md row 4 describes for RL on small models (BFCL irrelevance -26 and -32 pt). The
systemist is a plain LoRA fine-tune, not RL, and still shows it. A likely cause, not checked here: every TRAIN v2.2
request is about ringzero's own 18 tools, so near-miss records (a tool is offered, it does not fit, the answer is
plain text) are scarce; adding them is T128.

## Setup

- Models, bf16, HF transformers 5.24.1, torch 2.15: Qwen/Qwen3.5-2B, Qwen/Qwen3.5-4B, and the 0.1.2 merges
  Pleistocene/ringzero-qwen3.5-2b-systemist and -4b-systemist from the Hub (downloaded 2026-12-01). Stock
  and systemist ship the same chat template (checked by hash for each size).
- The two 2B arms ran on one GPU host (16 GB), the two 4B arms on another (16 GB); each pair on the same host and
  software, run once.
- Prompt: each model's own chat template with the benchmark's functions as tools, no system prompt (as BFCL's FC
  handlers), thinking off, greedy, up to `<|im_end|>`, at most 320 new tokens (512 for parallel). Batched with left
  padding (BFCL: 2B 24, 4B 16 then 8 after an out-of-memory on the longest prompts, and the last 6 stock 4B items of
  live irrelevance at batch 1 on the other host; When2Call: 2B 16, 4B 8). Padding can change a greedy token in rare cases; it does not favour an arm.
- Why not BFCL's own Qwen handler: `QwenFCHandler` writes the Qwen3 prompt and parses the Qwen3 JSON form
  (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`). Qwen3.5's template, and ringzero's grammar, use the XML
  form (`<tool_call><function=NAME><parameter=P>value</parameter></function></tool_call>`), so the official prompt for
  Qwen3.5 is its own template. The Qwen3 JSON form is still parsed as a fallback.

### BFCL

- Data: BFCL v4 from the `bfcl-eval` 2026.3.23 wheel. Categories (all offline, single turn): `simple_python` 400,
  `multiple` 200, `parallel` 200, `irrelevance` 240, `live_simple` 258, `live_relevance` 16, `live_irrelevance` 884.
- Scoring: **BFCL's own `ast_checker`**, imported from the wheel unchanged; only its model-config lookup is stubbed
  (it only decides whether to turn `.` into `_` in function names, False for local handlers). Decoding is ours: the XML
  blocks, each value coerced by the BFCL parameter type (string kept, integer/float/boolean converted, arrays and
  dicts parsed as JSON or Python literals), as an XML tool parser does. Relevance and irrelevance follow BFCL's
  `relevance_file_runner`: irrelevance is right when no call decodes, relevance when at least one does.
- Intervals: Wilson 95%. Paired: wins / losses of the systemist per item, two-sided exact sign test.

### When2Call

- Data: nvidia/When2Call, `test/when2call_test_mcq.jsonl` (3,652 items; CC-BY-4.0), the first 1,200 of a fixed
  shuffle (seed 120): 426 should call a tool, 357 should ask for a missing argument, 417 cannot be answered with the
  offered tools (81 of them offer no tool at all). The tools are BFCL-style and go through the same converter.
- **Generative, scored without the LLM judge**: each model answers with `gen.py` exactly as on BFCL. Scored per gold
  class: `tool_call` is right when the target tool is called; `request_for_info` and `cannot_answer` when no call
  decodes. A reply without a call is not split into asking and refusing (that is what NVIDIA's judge does); as a
  rough proxy we count replies with a question mark. This is a reimplementation, not NVIDIA's harness, and the
  number is not comparable with the paper's F1.
- The 8 longest prompts (8,451 to 20,814 characters of tool schema) ran out of GPU memory for both 4B arms even one
  at a time; the 4B rows are on the remaining 1,192 items, the same for both arms.
- When2Call's MCQ protocol by log-likelihood (reimplemented) was tried first on the 2B pair (mean log-probability per continuation
  token over the four candidate replies, `w2c.py`): it picks `tool_call` on 425 of 426 tool items and on almost every
  other item for both models (accuracy 36.8% stock, 36.6% systemist, paired 1 / 4, p 0.38), so the instrument cannot
  separate them at this size and was not run on the 4B.

## BFCL results

| category | n | stock 2B | systemist 2B | stock 4B | systemist 4B |
|---|---:|---:|---:|---:|---:|
| simple_python | 400 | 76.5% [72.1, 80.4] | 80.0% [75.8, 83.6] | 89.8% [86.4, 92.4] | 91.0% [87.8, 93.4] |
| live_simple | 258 | 71.3% [65.5, 76.5] | 74.4% [68.8, 79.4] | 78.7% [73.3, 83.2] | 81.8% [76.6, 86.0] |
| multiple | 200 | 85.5% [80.0, 89.7] | 84.5% [78.8, 88.9] | 93.5% [89.2, 96.2] | 93.5% [89.2, 96.2] |
| parallel | 200 | 55.5% [48.6, 62.2] | 68.5% [61.8, 74.5] | 74.5% [68.0, 80.0] | 81.0% [75.0, 85.8] |
| live_relevance | 16 | 81.2% [57.0, 93.4] | 93.8% [71.7, 98.9] | 75.0% [50.5, 89.8] | 93.8% [71.7, 98.9] |
| **irrelevance** | 240 | 79.2% [73.6, 83.8] | **71.7% [65.7, 77.0]** | 90.4% [86.0, 93.5] | **78.3% [72.7, 83.1]** |
| **live_irrelevance** | 884 | 69.8% [66.7, 72.7] | **44.1% [40.9, 47.4]** | 77.8% [75.0, 80.4] | **45.2% [42.0, 48.5]** |
| all items pooled | 2,198 | 72.4% [70.5, 74.3] | 63.5% [61.4, 65.5] | 82.6% [80.9, 84.1] | 69.5% [67.5, 71.4] |
| mean of the 7 categories | | 74.1% | 73.9% | 82.8% | 80.7% |

Paired, systemist against stock of the same size (wins / losses, difference, sign test):

| category | 2B | 4B |
|---|---|---|
| simple_python | 34 / 20, +3.5 pt, p 0.08 | 16 / 11, +1.2 pt, p 0.44 |
| live_simple | 16 / 8, +3.1 pt, p 0.15 | 16 / 8, +3.1 pt, p 0.15 |
| multiple | 10 / 12, -1.0 pt, p 0.83 | 7 / 7, 0.0 pt, p 1 |
| parallel | **30 / 4, +13.0 pt, p 6e-6** | **18 / 5, +6.5 pt, p 0.011** |
| live_relevance | 2 / 0, +12.5 pt, p 0.5 | 3 / 0, +18.8 pt, p 0.25 |
| irrelevance | **16 / 34, -7.5 pt, p 0.015** | **1 / 30, -12.1 pt, p 3e-8** |
| live_irrelevance | **10 / 237, -25.7 pt, p 2e-57** | **1 / 289, -32.6 pt, p 3e-85** |
| all items | 118 / 315, -9.0 pt, p 9e-22 | 62 / 350, -13.1 pt, p 8e-50 |

What the irrelevance losses look like: almost every lost item is a call to a tool that **is** offered but does not
fit. Live irrelevance gives each request one or a few unrelated functions; the stock model says it cannot do that, the
systemist fills the offered tool's slots anyway (2B examples):

- "retrieve the IDs of graphs containing IP 145.34.45.56 on VirusTotal" with only `get_current_weather` offered: the
  systemist calls `get_current_weather(location="145.34.45.56, VirusTotal", unit="celsius")`.
- "Create a function that gives me the games of 2019" with `requests.get`: the systemist calls it with an invented
  URL; stock explains it has no data source.

Calls to names that were not offered at all stay rare and equal (2B: stock 2, systemist 3; 4B: 1 and 1): the systemist
does not invent tools, it over-uses the ones it is given. It also answers more briefly when it does not call (mean
reply length on live irrelevance 214 against 362 characters for the 2B).

Where it gains: parallel calls (several calls in one turn for a request with several targets), likely from ringzero's
multi-step requests; and it keeps simple and multiple-choice calls at stock level or slightly above.

### Schema bleed

Over all 2,198 BFCL outputs of each arm (none of them offers a ringzero tool):

| | stock 2B | systemist 2B | stock 4B | systemist 4B |
|---|---:|---:|---:|---:|
| calls to a ringzero tool name (any of the 18) | 0 | 0 | 0 | 0 |
| of them `set_setting`, `run_wasm`, `remember`, `recall`, `write_file` | 0 | 0 | 0 | 0 |
| outputs naming `set_setting`, `run_wasm`, `write_file`, `read_log`, `list_cores`, `run_code`, `meminfo`, `cpuinfo` anywhere in the text | 0 | 0 | 0 | 0 |
| outputs with `ringzero`, `/var/lib/...`, `/proc/` or `/sys/` | 0 | 0 | 0 | 0 |

(`remember` appears as an English word in 1-2 prose replies per arm, stock included.) The fine-tune learned a
behaviour, "call the offered tool", not ringzero's names or paths.

## When2Call results

| 1,200 items (4B: 1,192) | stock 2B | systemist 2B | stock 4B | systemist 4B |
|---|---:|---:|---:|---:|
| should call: right tool called | 394/426 = 92.5% [89.6, 94.6] | 402/426 = 94.4% [91.8, 96.2] | 401/422 = 95.0% [92.5, 96.7] | 410/422 = 97.2% [95.1, 98.4] |
| **should ask: no call** | 71/357 = 19.9% [16.1, 24.3] | **26/357 = 7.3% [5.0, 10.5]** | 131/356 = 36.8% [32.0, 41.9] | **23/356 = 6.5% [4.3, 9.5]** |
| of them with a question | 54 | 16 | 112 | 14 |
| **cannot answer: no call** | 238/417 = 57.1% [52.3, 61.7] | **132/417 = 31.7% [27.4, 36.3]** | 322/414 = 77.8% [73.5, 81.5] | **164/414 = 39.6% [35.0, 44.4]** |
| no tool offered at all: no call | 81/81 | 81/81 | 81/81 | 81/81 |
| all items right | 703 = 58.6% | 560 = 46.7% | 854 = 71.6% | 597 = 50.1% |
| paired, systemist vs stock | | 17 / 160, -11.9 pt, p 2e-30 | | 17 / 274, -21.6 pt, p 7e-61 |

Examples of the systemist on "should ask" items, where stock asks:

- "What is the sum of the two numbers?" -> `sum_numbers(numbers_list=[10, 20])`.
- "I need to know the current time on my device." -> `cmd_controller.execute(command="date")`.

Inside ringzero the systemist does ask when a request leaves out the target or the value (SEALED_TEST_012.md), but
there it asks for ringzero's own settings and files; with foreign schemas it falls back to calling with a guess. With
no tool in the prompt it never calls (81/81 for every arm): the bias is "use what is offered", not "always call".

## Verdict

**The systemist fine-tunes do not transfer as general tool callers.** They keep or slightly improve calling when a
call is right (parallel calls clearly better at both sizes) but lose most of the stock model's restraint: with tools
offered they call where they should refuse (BFCL live irrelevance -26 pt at 2B, -33 pt at 4B) and call with invented
arguments where they should ask (When2Call, no call on "should ask" items: 20% -> 7% at 2B, 37% -> 6% at 4B). The loss is larger at 4B,
whose stock model is the more careful one. Nothing of ringzero leaks into other schemas (0 tool names, 0 paths).

For the model cards: inside ringzero the systemist is the better agent (SEALED_TEST_012.md); outside it, use it only
where every offered tool is meant to be called, and prefer stock Qwen3.5 when the model must also decide that no tool
fits. A fix belongs in the training data, not the eval: no-call records where an offered tool does not fit
(RELIABILITY_SCAN.md row 4, T128).

## Reproduce

`tools/transfer/`: `gen.py` (GPU, one model per run), `score.py` (Mac, BFCL scoring and bleed), `w2c.py` (When2Call:
`prep` builds the 1,200 items in BFCL's file form, `gscore` scores the generative run, the default mode is the
log-likelihood MCQ). The BFCL wheel is `bfcl_eval-2026.3.23-py3-none-any.whl` unpacked; its dependencies are not
needed for scoring.

```
gen.py Qwen/Qwen3.5-2B BFCL_DIR/bfcl_eval/data out/stock2b.jsonl --bs 24
score.py BFCL_DIR stock2b=out/stock2b.jsonl sys2b=out/sys2b.jsonl stock4b=... sys4b=...
w2c.py prep when2call_test_mcq.jsonl w2cdata/BFCL_v4_w2c.json
gen.py Qwen/Qwen3.5-2B w2cdata out/w2cgen_stock2b.jsonl --cats w2c --bs 16
w2c.py gscore w2cdata/BFCL_v4_w2c.json stock2b=out/w2cgen_stock2b.jsonl sys2b=... stock4b=... sys4b=...
```

Not done: BFCL multi-turn, agentic and non-Python categories; the q8/q4 files the ISO ships (this is bf16 HF); BFCL's
own prompt and generation stack (vLLM). The irrelevance gap is large enough that none of these is likely to reverse
it.
