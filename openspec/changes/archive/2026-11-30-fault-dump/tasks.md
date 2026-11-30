## 1. Code
- [x] 1.1 Dump and halt for exceptions and panics: registers, backtrace with symbols, context, log, NMI to the other CPUs
- [x] 1.2 RAM copy of the dump, saved to /var/lib/ringzero/crash/last.txt by the next boot
- [x] 1.3 IST stacks, guard pages under the boot, run and AP stacks
- [x] 1.4 FAULTTEST build flag and `!fault KIND`
## 2. Test
- [x] 2.1 tools/faulttest.py: every kind dumps, halts and is saved after a warm reset
- [x] 2.2 Boot tests, rztest and the selftest on a normal build
## 3. Docs
- [x] 3.1 docs/research/FAULT_DUMP.md, CHANGELOG.md
