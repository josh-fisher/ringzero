## 1. Code
- [x] 1.1 tools.rs: manifest parser (key=value, typed params, effects), JSON line, load at boot, exec, selftest
- [x] 1.2 agent.rs: BUILTIN_SPECS + specs(), Ty::Num, manifest JSON lines in the prefix, validate, dispatch, fx/asks/ask_low
- [x] 1.3 gram.rs: specs(), Ty::Num as Int with one '.'; wasm.rs: tool_argv, shared report
## 2. Test
- [x] 2.1 In-OS (4B q4, 16 vCPU KVM): selftests PASS, broken manifest skipped, loan loaded (19 tools, 2091 tokens)
- [x] 2.2 Calls: decimal rate with all four parameters, optional parameter left out, "12k at zero interest", cpuinfo unchanged
- [ ] 2.3 effects=writes and effects=asks in-OS, a gap in the optional parameters, write_file to /var/lib/ringzero/tools
- [ ] 2.4 tooleval and sealed-test runs with a manifest installed (does an extra tool change the built-in calls?)
## 3. Docs
- [x] 3.1 agent-tools delta spec, INFO.md programs section
- [ ] 3.2 MANUAL.md, README.md, ARCHITECTURE.md, site, /help (a command to list the loaded tools)
