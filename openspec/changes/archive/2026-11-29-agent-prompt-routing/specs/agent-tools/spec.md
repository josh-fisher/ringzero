## ADDED Requirements

### Requirement: System prompt names the state files
The system prompt SHALL name the files that answer common questions about the machine, read with cat: /proc/meminfo, /proc/cpuinfo, /proc/uptime, /proc/version, /proc/mounts, /proc/devices (drivers), /sys/class/block/vda/size and ro, /sys/bus/pci/devices, /sys/power/state (write disk to hibernate), /etc/hostname and /etc/os-release, and SHALL tell the model to answer questions about the machine from these files, not with run_code or run_wasm.
Source: kernel/src/agent.rs SYSTEM

#### Scenario: Kernel version
- **WHEN** the user asks which kernel version runs
- **THEN** the boot prefix names /proc/version as the file to read

### Requirement: Ask when the target is missing
The system prompt SHALL tell the model that when a request does not say which file, value or target, it calls no tool, asks the user, and never fills the missing part in from memory notes.
Source: kernel/src/agent.rs SYSTEM

#### Scenario: No file named
- **WHEN** the user writes "remove that one" with no file named
- **THEN** the boot prefix tells the model to ask which file instead of calling a tool

### Requirement: Settings the agent cannot change
The system prompt SHALL say that set_setting changes only temperature, cores and keyboard, that every other ringzero setting (think, seed, slot, compact, constrain, spec, confidence, color, rounds) is set by the user with `!set KEY VALUE`, that the model then calls no tool and tells the user that command, and that it says so for a setting ringzero does not have.
Source: kernel/src/agent.rs SYSTEM

#### Scenario: Seed
- **WHEN** the user asks the agent to set the seed to 42
- **THEN** the boot prefix tells the model to answer with `!set seed 42` and call no tool

### Requirement: set_setting description
The set_setting description SHALL give the range of temperature (0 to 2, 0 = greedy), say that fewer cores make inference slower, name the keyboard layouts us and it, and say that it changes no other setting.
Source: kernel/src/agent.rs TOOLS

#### Scenario: Slower inference
- **WHEN** the user asks to slow down the inference
- **THEN** the set_setting description tells the model that fewer cores are slower

### Requirement: Memory tools are about the user
The recall description SHALL say that it searches the user's saved facts, notes and past conversations and is not for the machine itself (hostname, version, settings), which is read from /proc, /sys or /etc; the remember description SHALL say to call it whenever the user asks to remember a fact about themselves, and not for settings; the forget description SHALL say to call it directly with the likely key, because a wrong key returns the saved keys.
Source: kernel/src/agent.rs TOOLS

#### Scenario: Hostname question
- **WHEN** the user asks what this machine is called
- **THEN** the recall description points the model to /etc instead of the memory

### Requirement: Listing and reading are not programs
The run_wasm description SHALL not name ls among the /bin programs and SHALL say that a directory is listed with ls and a file read with cat, not with a program.
Source: kernel/src/agent.rs TOOLS

#### Scenario: List a folder
- **WHEN** the user asks to list /demo
- **THEN** the boot prefix points the model to the ls tool, not to run_wasm /bin/ls
