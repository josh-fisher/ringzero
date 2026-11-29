## MODIFIED Requirements

### Requirement: /proc files
The system SHALL serve a virtual directory /proc with the files cpuinfo, meminfo, uptime, version, devices, kmsg, mounts, judge and bus/pci/devices (directories bus and bus/pci), generated when read, and SHALL list `proc/` in the root directory.
Source: kernel/src/procfs.rs ENTRIES, entry, list, read; kernel/src/fs.rs list, mount_of

#### Scenario: Listing
- **WHEN** the user types `!ls /proc`
- **THEN** the shell lists bus/, cpuinfo, devices, judge, kmsg, meminfo, mounts, uptime and version with their sizes

#### Scenario: Unknown file
- **WHEN** a program opens /proc/nope
- **THEN** it gets not found (WASI ENOENT)

## ADDED Requirements

### Requirement: /proc judge
/proc/judge SHALL hold the goal judge's switch (`judge: on|off`), its model (`decider-0.8b (T103 tune), Q8_0` or `not loaded`), the threshold, the counts of turns judged done, judged not done and skipped since boot, and the last 64 verdict lines, oldest first; each verdict line is the `[judge]` line the console printed.
Source: kernel/src/judge.rs proc, record; kernel/src/procfs.rs ENTRIES, read

#### Scenario: A verdict
- **WHEN** judge is on, a turn with tool calls ends and the user types `!cat /proc/judge`
- **THEN** the last line starts with `[judge] P(goal reached)` and names the verdict and the request
