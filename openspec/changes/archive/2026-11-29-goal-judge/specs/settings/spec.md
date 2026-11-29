## MODIFIED Requirements

### Requirement: Setting keys
`!set` SHALL accept exactly these keys: temperature (alias temp), cores, keyboard (alias kbd), think, compact, snappool, consolidate, slot, constrain, spec, gramdraft, confidence, seed, color, rounds, judge; Tab SHALL complete the 16 main names; any other key SHALL be refused with `error: unknown setting '<key>' (...)` listing every main name, and nothing changes.
Source: kernel/src/shell.rs SETTINGS, set_setting

#### Scenario: Unknown key
- **WHEN** the user sets the key colour, which does not exist
- **THEN** the shell prints `error: unknown setting 'colour' (temperature, cores, keyboard, think, compact, snappool, consolidate, slot, constrain, spec, gramdraft, confidence, seed, color, rounds, judge)`

### Requirement: On/off values
The on/off settings (think, constrain, confidence, gramdraft, color, judge) SHALL accept `on`, `1` or `true` for on and `off`, `0` or `false` for off; any other value SHALL be refused with `error: <key> must be on or off`, the setting SHALL keep its value and nothing SHALL be logged.
Source: kernel/src/shell.rs onoff, set_setting

#### Scenario: Typo refused
- **WHEN** think is on and the user types `!set think of`
- **THEN** the shell prints `error: think must be on or off` and think stays on

#### Scenario: Zero means off
- **WHEN** the user types `!set gramdraft 0`
- **THEN** the shell prints `gramdraft = off (inside a tool call the grammar's continuation is the speculative draft)`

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
| `!set judge` |  | on, off | off | no | judge (on\|off: end-of-turn goal judge, verdicts in /proc/judge) |

## ADDED Requirements

### Requirement: judge
`!set judge V` SHALL switch the end-of-turn goal judge: on prints `judge = on (after a turn with tool calls the goal judge checks it; not done: a hint and up to 2 more tool rounds; verdicts in /proc/judge)`, or `judge = on, but no judge model is loaded (judge.asmbin)` when the ISO has no judge module (nothing is judged then); off prints `judge = off`; other values SHALL be refused. Default off. Not saved.
Source: kernel/src/shell.rs set_setting; kernel/src/judge.rs ON

#### Scenario: On with the module
- **WHEN** the ISO has boot/judge.asmbin and the user types `!set judge on`
- **THEN** the shell prints the on line and the next turn with tool calls is judged

#### Scenario: On without the module
- **WHEN** the ISO has no judge module and the user types `!set judge on`
- **THEN** the shell prints `judge = on, but no judge model is loaded (judge.asmbin)` and turns run as with judge off
