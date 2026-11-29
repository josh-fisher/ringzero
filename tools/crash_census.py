#!/usr/bin/env python3
"""crash_census.py (T110): scan in-OS serial logs and harness outputs for faults, stops and hangs.

  crash_census.py scan ROOT...    one JSON line per log file (deduplicated by content): boots, agent turns, events,
                                  and the tail of a serial log whose last boot did not end idle at a prompt
  crash_census.py sum FILE...     merge scan outputs (several hosts), dedupe again, print totals and every event
  crash_census.py selftest

Boot = a "boot: Limine" line. Agent turn = a prompt line with text that is not a !cmd or /cmd. Events: CPU
exceptions (idt.rs), PANIC (main.rs panic handler), model_init / M0 failures, harness timeouts (tooleval
<<timeout>>, m8test, boottest verdicts), wasm traps and budget/heap stops (wasm.rs, upy.rs), fleet kills (124/137).
Read-only: it never writes next to the logs. See docs/research/CRASH_CENSUS.md."""
import hashlib, json, os, re, sys

ANSI = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]")
PROMPT = re.compile(r"ringzero\[[^\]]*\]> (.*)")
SIGS = [
    ("exception", r"\*\*\* EXCEPTION vec=.*"),
    ("panic", r"PANIC: .*"),
    ("boot_fail", r"M0 FAIL.*|model_init failed.*"),
    ("harness_timeout", r"<<timeout>>|stopped at step \d+: \w+|^\s*(\S+\s+)?(CRASH|TIMEOUT)\s*$"),
    ("wasm_trap", r"trap: .*"),
    ("budget_stop", r"stopped: time budget exceeded.*|aborted: time budget.*|\baborted in \d+ ms.*"),
    ("heap_stop", r"stopped: the kernel heap ran low.*"),
    ("fleet_kill", r"(exit(ed)?( code)?[ =:]+(124|137)\b|rc[ =:]+(124|137)\b|killed by (the )?watchdog.*)"),
]
SIGS = [(k, re.compile(rx, re.I if k == "fleet_kill" else 0)) for k, rx in SIGS]
SKIP_DIRS = {".git", "target", "node_modules", "models", "micropython", "__pycache__", ".venv", "venv", "lib"}
EXT = (".log", ".txt", ".out", ".json", ".jsonl")


def scan_text(txt):
    lines = txt.splitlines()
    turns, last, ev = 0, "", []
    for ln in lines:
        m = PROMPT.search(ln)
        if m and m.group(1).strip() and m.group(1).strip()[0] not in "!/":
            turns, last = turns + 1, m.group(1).strip()[:90]
        for k, rx in SIGS:
            mm = rx.search(ln)
            if mm:
                ev.append({"k": k, "line": mm.group(0)[:200], "last": last})
    boots, tail = txt.count("boot: Limine"), ""
    if boots:  # did the last boot end idle at a prompt?
        nz = [l for l in lines if l.strip()]
        m = PROMPT.search(nz[-1]) if nz else None
        if not m or m.group(1).strip():
            tail = " || ".join(x[:120] for x in nz[-3:])
    return {"boots": boots, "turns": turns, "ev": ev, "tail": tail, "last": last}


def scan(roots):
    seen = set()
    for root in roots:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in SKIP_DIRS]
            for fn in fns:
                p = os.path.join(dp, fn)
                if not (fn.endswith(EXT) or fn.startswith("serial")) or os.path.islink(p):
                    continue
                try:
                    if os.path.getsize(p) > 60 << 20:
                        continue
                    raw = open(p, "rb").read()
                except OSError:
                    continue
                h = hashlib.sha1(raw).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                r = scan_text(ANSI.sub(b"", raw).decode("utf-8", "replace"))
                if r["boots"] or r["turns"] or r["ev"]:
                    print(json.dumps({"path": p, "size": len(raw), **r}))


def summary(files):
    seen, rows = set(), []
    for f in files:
        for l in open(f):
            r = json.loads(l)
            k = (r["size"], r["boots"], r["turns"])  # same log copied to another host or worktree
            if k not in seen:
                seen.add(k)
                rows.append(r)
    serial = [r for r in rows if r["boots"]]
    paths = {r["path"] for r in serial}
    # boottest stdout (X.out) repeats X/timed.log
    serial = [r for r in serial if not (r["path"].endswith(".out") and r["path"][:-4] + "/timed.log" in paths)]
    print("serial logs %d, boots %d, agent turns %d" % (len(serial), sum(r["boots"] for r in serial),
                                                       sum(r["turns"] for r in serial)))
    for r in serial:
        for e in r["ev"]:
            print("%-15s %s | %s | turn: %s" % (e["k"], r["path"], e["line"][:100], e["last"][:60]))
        if r["tail"]:
            print("%-15s %s | %s" % ("unfinished", r["path"], r["tail"][-200:]))


def selftest():
    r = scan_text("boot: Limine 11\nringzero[main]> !set x\nringzero[main]> ciao\n"
                  "*** EXCEPTION vec=13 (#GP general protection) err=0x0 rip=0x1 -> halt\n"
                  "[tool] -> [stopped: time budget exceeded]\n")
    assert (r["boots"], r["turns"]) == (1, 1), r
    assert [e["k"] for e in r["ev"]] == ["exception", "budget_stop"], r["ev"]
    assert r["ev"][0]["last"] == "ciao" and r["tail"], r
    assert not scan_text("boot: Limine\nringzero[main]> \n")["tail"]
    print("selftest PASS")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    {"scan": lambda: scan(args), "sum": lambda: summary(args), "selftest": selftest}.get(
        cmd, lambda: sys.exit(__doc__))()
