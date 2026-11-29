## Why
T82 (docs/research/TOOLEVAL_300.md) and the T92/T93 runs show set_setting calls whose value set_setting can never
accept: `cores=0`, `cores=16` on 8 cores, `cores=off`, `temperature=on`, `temperature=42`, `keyboard=ios-dev`,
`keyboard=keyboard` (22 of 102 set_setting calls in the T93 and T82 raw runs). The wrong types among them
(`cores=off`, `temperature=on`, `value=keyboard`) can never be right. Many are confident (T82: 7 of 11
wrong settings calls at a margin of 0.89 or more), so T28 cannot catch them. The tool-call grammar already knows
the key; the value rule is exact and lives in set_setting. The same holds for the path of the disk tools: a path
that does not start with `/` always fails (`path must be absolute`).

## What Changes
- The tool-call grammar accepts set_setting's value, when the key came first, only with the type set_setting parses
  for that key: temperature a decimal number, cores digits (shell::agent_value, next to set_setting). Ranges are not
  enforced: the eval labels count `set cores to 16` -> `set_setting(cores, 16)` as right, and set_setting's error
  tells the user the limits. A value before its key stays free. A masked value is a steered call, so set_setting
  does not run.
- The path of ls, cat, write_file, mkdir and rm starts with `/`: the grammar masks any other first byte. That is not
  a steer: the agent has no working directory, so the path is the one the model wrote, from the root.
- The set_setting key enum (AGENT_KEYS) is generated from a new Agent column of the settings table by
  tools/spec_gen.py, and the agent self test checks that the tool description shows the same enum.
- The prompt is unchanged (1917 tokens): the only line whose content the grammar enforces, "No other setting." in
  the set_setting description, was measured without; the 2B then called `set_setting(cores=256)` for "set snappool to
  256" and lost two classes, so it stays.
- Rules that stay out of the grammar, because a value outside them can be right or no call ever produced one: setting
  ranges and keyboard layouts, the /var/lib/ringzero write ban, `.`/`..` components, read_log's 1..256 clamp, run_wasm program names, run_code
  imports.

## Impact
- kernel/src/gram.rs (states Path and Val), kernel/src/agent.rs (Ty::Path, Ty::Setting, AGENT_KEYS, selftest),
  kernel/src/shell.rs (agent_value), tools/spec_gen.py, INFO.md (generated settings table).
- Specs: decoding (Tool-call grammar values), agent-tools (Tool parameters, Boot self test), settings (Settings
  table, Agent can change three settings).
