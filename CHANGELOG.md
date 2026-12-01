# Changelog

Release notes for each published version live in `release/NOTES.md` and on the GitHub releases page. This file
collects what is on `main` and not yet released, so the next release notes can be written from it.

## Unreleased (since 0.1.2)

| Change | What it brings | Measured gain |
|---|---|---|
| `!set` values survive an upgrade (T124) | temperature, think, compact, constrain, color and rounds are also written to `/var/lib/ringzero/settings` (key=value) and loaded at a boot that resumes no hibernation image, so a new kernel keeps them | functional: 0.1.2 reset them to the defaults after an upgrade |
