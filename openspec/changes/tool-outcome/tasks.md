## 1. Code
- [x] 1.1 exec and fs_tool return an Outcome (Ran, Refused, Declined, Failed) set where the kernel decides
- [x] 1.2 ask: declined, the turn-ending "no" and destructive from the outcome, not the result text
## 2. Test
- [x] 2.1 Boot self-test, no I/O: turn flags per outcome (ran with NOT RUN/error output, declined, failed, refused)
- [ ] 2.2 Build and boot on the build box: the self-test line reads PASS
## 3. Docs
- [x] 3.1 agent-tools spec, CHANGELOG.md
