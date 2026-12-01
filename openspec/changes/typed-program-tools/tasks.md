## 1. Code
- [x] 1.1 tools.rs: manifest parser (key=value, typed params, effects), JSON line, load at boot, exec, selftest
- [x] 1.2 agent.rs: BUILTIN_SPECS + specs(), Ty::Num, manifest JSON lines in the prefix, validate, dispatch, fx/asks/ask_low
- [x] 1.3 gram.rs: specs(), Ty::Num as Int with one '.'; wasm.rs: tool_argv, shared report
## 2. Test
- [x] 2.1 In-OS (4B q4, 16 vCPU KVM): selftests PASS, broken manifest skipped, loan loaded (19 tools, 2091 tokens)
- [x] 2.2 Calls: decimal rate with all four parameters, optional parameter left out, "12k at zero interest", cpuinfo unchanged
- [x] 2.3 effects=writes (add_note: runs at high confidence, /undo notes it, asks under CONF_ASK=100), effects=asks
      (delete_note: asks at margin 1.00, no keeps the file, y deletes it), the argv gap rule (selftest),
      write_file and a program's touch into /var/lib/ringzero/tools refused
- [ ] 2.4 tooleval and sealed-test runs with a manifest installed (does an extra tool change the built-in calls?)
## 2b. Review (CodeRabbit on PR #1)
- [x] exact /bin/PROGRAM.wasm and a missing-module error; JSON line and total prompt budget; number form;
      enum characters, at most 32 values, no duplicates; /undo list from tools::Outcome; INFO example comments
- [x] WASI rename refuses /, /var and /var/lib (staged-copy swap of /var/lib/ringzero)
- [x] program output that starts with "NOT RUN" gets "(program output) " (manifest tools)
- [ ] ask's decline detection from a structured outcome for every tool: separate issue (pre-existing, all tools)
## 3. Docs
- [x] 3.1 agent-tools delta spec, INFO.md programs section
- [ ] 3.2 MANUAL.md, README.md, ARCHITECTURE.md, site, /help (a command to list the loaded tools)
