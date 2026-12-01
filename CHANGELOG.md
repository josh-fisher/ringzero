# Changelog

Release notes for each published version live in `release/NOTES.md` and on the GitHub releases page. This file
collects what is on `main` and not yet released, so the next release notes can be written from it.

## Unreleased (since 0.1.2)

| Change | What it brings | Measured gain |
|---|---|---|
| A program's output can no longer pass as a declined call (T130, issue #2) | the kernel records whether a call ran, was refused, declined or failed when it decides, and the turn's "no", the judge's guards and the destructive-call check read that instead of the result text, so run_wasm, run_code or cat output that starts with `NOT RUN` or `error` counts as a call that ran | functional: before, such output ended the turn as "Not done ... Nothing was changed" |
| `!set` values survive an upgrade (T124) | temperature, think, compact, constrain, color and rounds are also written to `/var/lib/ringzero/settings` (key=value) and loaded at a boot that resumes no hibernation image, so a new kernel keeps them | functional: 0.1.2 reset them to the defaults after an upgrade |
