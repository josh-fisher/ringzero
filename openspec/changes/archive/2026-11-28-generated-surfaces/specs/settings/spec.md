## ADDED Requirements

### Requirement: Settings table
The settings SHALL be the keys of the table below, in its order, with these values, defaults and hibernation behaviour; the requirement of each key has the exact messages. The /help column is the key's part of the `!set` help text. tools/spec_gen.py writes SETTINGS and the `!set` help in kernel/src/shell.rs and the settings table in INFO.md from this table.
Source: kernel/src/shell.rs SETTINGS, CMDS, set_setting; tools/spec_gen.py

#### Scenario: Help of !set
- **WHEN** the user types `/help`
- **THEN** the `!set` entry lists the /help column of every row, in this order, after `<key> <value>`

#### Table

| Key | Also | Values | Default | Saved | /help |
|---|---|---|---|---|---|
| `!set temperature` | alias `temp`, `/temp T` | 0..2: 0 greedy, above 0 top-p 0.95 sampling | 0 (greedy) | yes | temperature |
| `!set cores` | `!cores N` | 1..the worker threads online | every core online | no | cores |
| `!set keyboard` | alias `kbd`, `!kbd L` | us, it | it | no | keyboard |
| `!set think` | `/think on\|off` | on, off | off | yes | think |
| `!set compact` |  | percent 1..95 of the context fill | 75 | yes | compact (percent) |
| `!set snappool` |  | MiB, 64..the pool size | the whole pool | yes, with the snapshot tree | snappool (MiB) |
| `!set consolidate` |  | idle seconds, 0 = only `/consolidate` | 60 | no | consolidate (idle s, 0 = off) |
| `!set slot` |  | tokens 0..1000, 0 = no memory slot | 200 | no | slot (tokens, 0 = off) |
| `!set constrain` |  | on, off | on | yes | constrain (on\|off: tool-call grammar) |
| `!set spec` |  | on, off, or the longest draft 1..15 | on, drafts up to 8 | no | spec (on\|off\|N: speculative decoding, N = longest draft) |
| `!set gramdraft` |  | on, off | on | no | gramdraft (on\|off: tool-call text the grammar implies as a draft) |
| `!set confidence` |  | on, off | on | no | confidence (on\|off: margin of a tool call's decision tokens, low ones ask first) |
| `!set seed` |  | a positive integer | 42 | stored with every snapshot point | seed (sampler RNG) |
| `!set color` |  | on, off | on | yes | color (on\|off: role colors on both consoles) |
| `!set rounds` |  | 1..20 | 10 (build option ROUNDS) | yes | rounds (tool rounds per question, 1..20) |
