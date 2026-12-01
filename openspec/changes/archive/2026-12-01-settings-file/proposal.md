## Why
The 0.1.2 upgrade check (docs/research/RELEASE_012_CHECKS.md, row 4) showed that `!set` values live only in the
hibernation image. A new kernel does not resume an image written by an older one, so every upgrade puts temperature,
rounds and the other saved settings back to their defaults.

## What Changes
- Every applied `!set` (and the agent's set_setting) of a saved setting writes the saved settings to
  `/var/lib/ringzero/settings`, one `key=value` per line, atomically (`settings.new`, then it replaces `settings`).
- A boot that does not resume a hibernation image loads that file. Unknown keys and refused values are skipped with
  one log line each; a missing file means defaults. A resumed image still restores the settings as before.
- The saved settings are the hibernation ones: temperature, think, compact, constrain, color, rounds. snappool stays
  with the snapshot tree, seed with the snapshot points; the other settings stay session-only.

## Impact
- kernel/src/setfile.rs (new), kernel/src/shell.rs (set_setting), kernel/src/hib.rs (boot).
- Specs: settings. Docs: MANUAL.md, CHANGELOG.md.
