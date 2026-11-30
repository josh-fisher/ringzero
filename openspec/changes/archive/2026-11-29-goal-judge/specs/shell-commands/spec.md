## MODIFIED Requirements

### Requirement: Command table
The shell SHALL have exactly the commands of the table below, in its order, with its prefixes, Tab completion arguments, usage and help; `/help` SHALL print each once per prefix as `  <prefix><name padded to 9> <usage>  <help>`, or the help alone without a usage. For `!set` the Tab arguments are the setting keys and the help is the /help column of the settings table joined with `, `.
Source: kernel/src/shell.rs CMDS, help; tools/spec_gen.py

#### Scenario: A line of /help
- **WHEN** the user types `/help`
- **THEN** the `!log` entry prints as `  !log      [N]  last N kernel log lines (20)`

#### Scenario: Generated table matches
- **WHEN** a row of this table changes and tools/spec_gen.py has not been run
- **THEN** tools/spec_check.py fails naming the generated block in kernel/src/shell.rs and INFO.md

#### Table

| Command | Tab arguments | Usage | Help |
|---|---|---|---|
| `!help` `/help` |  |  | this help |
| `!mem` |  |  | memory: total, free, model, engine arena |
| `!cpu` |  |  | CPU model, clock, features |
| `!cores` |  | `[N]` | cores online; N = cores used for inference |
| `!log` |  | `[N]` | last N kernel log lines (20) |
| `!uptime` |  |  | time since boot |
| `!kbd` | `us` `it` | `[us\|it]` | PS/2 keyboard layout |
| `!set` | the setting keys | `<key> <value>` | the /help text of every setting key, comma separated (settings table) |
| `!park` | `off` `idle` | `off\|idle\|<usec>` | worker core parking |
| `!stats` `/stats` |  |  | threads, parking, arena, context |
| `!ls` |  | `[PATH]` | list a directory on the disk (default /) |
| `!cat` |  | `PATH` | print a file |
| `!write` |  | `PATH TEXT` | create or replace a file (\n in TEXT = new line) |
| `!mkdir` |  | `PATH` | create a directory (and missing parents) |
| `!rm` | `-r` | `[-r] PATH` | delete a file, or a directory with -r (asks y/N) |
| `!df` |  |  | disk size and free space |
| `!sync` |  |  | flush the disk (poweroff and reboot do it too) |
| `!py` | `-f` | `CODE \| -f PATH` | run MicroPython (one line echoes values; 10 s budget, Ctrl-C stops it) |
| `!wasm` |  | `PATH\|NAME [ARGS] [< FILE]` | run a WASI program (NAME = /bin/NAME.wasm, else a coreutils tool; 60 s budget, Ctrl-C stops it) |
| `!run` |  | `NAME [ARGS] [< FILE]` | same as !wasm |
| `!poweroff` |  |  | power off now |
| `!reboot` |  |  | reboot now |
| `/clear` |  |  | clear the screen, new conversation |
| `/ctx` |  |  | context fill (tokens in use / 32768) |
| `/compact` |  |  | summarize the conversation and rebuild the context now |
| `/history` |  | `[N]` | raw transcript, kept across compactions (40) |
| `/think` | `on` `off` | `on\|off` | model thinking |
| `/temp` |  | `<0..2>` | sampling temperature, 0 = greedy |
| `/undo` |  | `[N]` | back N turns (the model's state only, not the machine) |
| `/redo` |  | `[N]` | forward again after an undo |
| `/retry` |  |  | ask the last question again (temp 0: the same answer) |
| `/tree` | `all` | `[all]` | points, branches and saves |
| `/branch` |  | `NAME` | start a branch here and switch to it |
| `/switch` |  | `NAME\|#ID` | go to a branch, a save or a point |
| `/save` |  | `NAME` | keep this point (never evicted) |
| `/load` |  | `NAME` | go to a saved point |
| `/drop` |  | `NAME\|#ID` | delete a branch, a save or a point |
| `/snap` |  |  | snapshot status: point, pool, timings |
| `/read` | `clear` | `PATH \| clear` | put a text file (64 KiB at most) into the conversation; its engine state is cached in /var/lib/ringzero/cache/docs and loaded instead of a prefill next time (alone: the cache, clear: delete it) |
| `/hibernate` | `discard` `status` | `[discard\|status]` | save the conversation and its points to the disk (!poweroff does it too); the next boot resumes it |
| `/agentd` | `log` `merge-legacy` | `[log [N] \| merge-legacy [DIR]]` | memory subsystem: stores, index, queue, consolidation, decisions; merge-legacy merges what an older kernel wrote (/var/lib/ringzero/legacy) |
| `/facts` |  |  | saved facts (key = value, source, time) |
| `/remember` |  | `KEY VALUE` | save a fact |
| `/forget` |  | `KEY` | delete a fact (asks y/N) |
| `/consolidate` | `&` | `[&]` | summarize this session into an episode and facts now (&: on the background stream, next to the next answers) |
| `/embed` | `-q` `-v` | `[-q] [-v] TEXT` | embed TEXT (-q: as a query, -v: print all values) |
| `/judge` | `-v` | `[-v] STATE` | debug: the goal judge on a turn state (\\n = new line): P of each choice, P(goal reached), verdict, tokens, time; -v also prints the prompt's token ids |
| `/index` | `add` `stats` `clear` `dim` | `add TEXT \| stats \| clear (rebuild) \| dim N` | the memory index |
| `/search` |  | `QUERY` | top 5 in the memory index (embedding + gated BM25) |
| `/man` |  | `[TOPIC\|check]` | search the built-in manual (alone: list its sections; check: baked vectors vs a fresh embedding) |
| `/bench` |  |  | 64-token decode bench (the conversation is restored after) |
| `/fill` |  | `<tokens>` | prefill + decode speed at that context fill |
| `/gen` |  | `<n> <text>` | debug: greedy ids + logit margins |
| `/prefill` | `avx2` `vnni` | `[B] [avx2\|vnni]` | prompt block (1 = per token, 64 max) and matmul kernel: time the boot prefix + state hash |
| `/spec` |  | `[N]` | debug: speculative verifier logits for N positions (16) vs one transformer_forward each, and their times |
| `/multi` |  | `[N] [T]` | N streams decoded together vs alone: aggregate tok/s, ids and logits the same (T tokens each, 64) |
