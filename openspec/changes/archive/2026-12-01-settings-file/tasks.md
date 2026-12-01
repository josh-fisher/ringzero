## 1. Code
- [x] 1.1 Write /var/lib/ringzero/settings on every applied change of a saved setting (temp file, then rename)
- [x] 1.2 Load it at a boot without a resumed image; skip unknown keys and refused values with a log line each
## 2. Test
- [x] 2.1 In-OS: settings kept across a kernel change, corrupt and missing file, resume, BIOS and UEFI, selftest, rztest
## 3. Docs
- [x] 3.1 Settings spec, MANUAL.md, CHANGELOG.md
