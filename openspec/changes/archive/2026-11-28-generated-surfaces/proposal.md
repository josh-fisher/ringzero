## Why
The command list, the `!set` keys and their /help text live in three places: the specs, INFO.md and the CMDS table
in kernel/src/shell.rs. tools/spec_check.py only compares the names, so a usage string, a help text or a default
can drift between them (T56). The specs are the contract, so the other surfaces should be written from them.

## What Changes
- The shell-commands spec gets a command table: every command in /help order with its prefixes, Tab arguments,
  usage and help text, exactly as /help prints them today.
- The settings spec gets a settings table: every `!set` key with its values, default, whether hibernation saves
  it, other ways to set it and its fragment of the `!set` help text.
- tools/spec_gen.py writes, between generated-block markers, CMDS and SETTINGS in kernel/src/shell.rs and two
  tables in INFO.md (commands, settings). tools/spec_check.py fails when a block differs from what the generator
  would write. The parsing shared by spec_check, spec_gen and wiki_gen moves to tools/specs.py.
- No behaviour change: /help prints the same lines in the same order.

## Impact
- kernel/src/shell.rs CMDS, SETTINGS (now generated); INFO.md command and settings tables.
- tools/specs.py (new), tools/spec_gen.py (new), tools/spec_check.py, tools/wiki_gen.py, tools/release.sh.
- docs/SURFACES.md, AGENTS.md rules.
