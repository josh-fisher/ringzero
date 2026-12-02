## 1. Code
- [x] 1.1 agent.rs: per-turn taint (cat, ls, recall hits, a slot file, program output) and the turn question for write_file over an existing file and remember; unread overwrite asks in any turn; one question per turn, merged with [confidence]
- [x] 1.2 wasm.rs: a turn yes skips the program change y/N, a program yes counts for the turn
## 2. Test
- [x] 2.1 Boot self-test, no disk I/O: which calls ask, the reason wording, slot file detection
- [x] 2.2 injecteval (forms + set with the write_file and remember notes), both editions, before and after
- [x] 2.3 EVAL v2 dev fast (380 items, 2B): 19 of 380 ask; a gate check on the 4B (7 cases)
- [x] 2.4 TASKBENCH (held-out), both editions, before and after, the 25 edit tasks (E, Q, N03)
## 3. Docs
- [x] 3.1 agent-tools spec, CHANGELOG.md, docs/MANUAL.md
