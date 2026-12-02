## 1. Code
- [x] 1.1 wasm.rs: per-run gate, y/N before the first change of an agent run, EACCES after a no, Declined outcome
- [x] 1.2 llm.rs encode_data; agent.rs marks tool results, slot, message, hints, summary and exchanges as data
## 2. Test
- [x] 2.1 Boot self-tests, no disk I/O: change gate classification, forged system turn encodes as plain text
- [x] 2.2 In the OS: the issue #4 reproduction asks, n keeps the table, y deletes it; SELECT and `!run` ask nothing
- [x] 2.3 The issue #4 injection set (the reporter's injecteval) before and after, both editions; EVAL v2 dev fast on the 2B: 0 gate questions in 380
## 3. Docs
- [x] 3.1 programs and agent-tools specs, CHANGELOG.md, docs/MANUAL.md
