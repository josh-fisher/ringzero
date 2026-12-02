# Changelog

Release notes for each published version live in `release/NOTES.md` and on the GitHub releases page. This file
collects what is on `main` and not yet released, so the next release notes can be written from it.

## Unreleased (since 0.1.2)

| Change | What it brings | Measured gain |
|---|---|---|
| Programs the agent runs ask before changing files (T131, reported by josh-fisher, #4) | a file the agent read could make it run `sqlite3 /shop.db "DELETE FROM products"` with no question. Now the first change a run_wasm program makes (write, create, truncate, delete, rename, mkdir) asks y/N once per run; n fails it and every later change, and the turn says nothing was changed. Read-only runs and `!run` ask nothing. Text from files, programs and memory can no longer produce chat-template tokens such as `<\|im_start\|>` | security: the reporter's injection set (17 requests per edition, every y/N answered n): changes made with no y/N 12 -> 0 on the 4B and 4 -> 0 on the 2B (docs/spikes/injection-t131) |
| A program's output can no longer pass as a declined call (T130, issue #2) | the kernel records whether a call ran, was refused, declined or failed when it decides, and the turn's "no", the judge's guards and the destructive-call check read that instead of the result text, so run_wasm, run_code or cat output that starts with `NOT RUN` or `error` counts as a call that ran | functional: before, such output ended the turn as "Not done ... Nothing was changed" |
| `!set` values survive an upgrade (T124) | temperature, think, compact, constrain, color and rounds are also written to `/var/lib/ringzero/settings` (key=value) and loaded at a boot that resumes no hibernation image, so a new kernel keeps them | functional: 0.1.2 reset them to the defaults after an upgrade |
