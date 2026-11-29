## Why
The T82 tool-call set (docs/research/TOOLEVAL_300.md) found four failure classes on the 4B q4 that the prompt can
reach without a fine-tune: the agent ran a program (run_code `import os`, run_wasm /bin/df) where a file holds the
answer (17 cases), mapped a `!set` key it cannot change onto set_setting ("imposta il seed a 42" ran
temperature=42, 11 cases), acted on a request that names no file, value or target (9 cases), and searched its
memory for the machine's own state (5 cases).

## What Changes
- System prompt: it names the files that answer common questions (/proc/version, /proc/mounts,
  /sys/class/block/vda/size and ro, /sys/bus/pci/devices, /sys/power/state, /etc/hostname, /etc/os-release, next
  to /proc/meminfo, cpuinfo, uptime and devices) and says to answer questions about the machine from them, not with
  run_code or run_wasm; when a request does not say which file, value or target, the agent asks instead of calling
  a tool; set_setting changes only temperature, cores and keyboard, and for every other ringzero setting the agent
  answers with the `!set KEY VALUE` command.
- Tool descriptions: set_setting gives the temperature range, says fewer cores are slower and that it changes no
  other setting; recall is the user's memory, not the machine's state; remember is called whenever the user asks
  to remember a fact, not for settings; forget is called with the likely key (a wrong key returns the saved keys);
  run_wasm no longer lists ls among its programs and says to list and read with ls and cat; the ls description is
  shorter (the system prompt names /proc/devices).
- The boot prefix grows from 1652 to 1901 tokens (first-boot prefill on the 4B q4: 19.8 s to 23.6 s).
- Docs: INFO.md (agent and /proc paragraph), the MANUAL Settings section.

## Impact
- kernel/src/agent.rs SYSTEM, TOOLS; tools/tooleval.py (SPLIT for the tune / held-out runs).
- Specs: agent-tools (four added requirements).
