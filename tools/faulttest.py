#!/usr/bin/env python3
"""faulttest.py ISO OUTDIR [KIND ...] : T112 fault dump test. Needs an ISO built with `make iso FAULTTEST=1` and
DISK=img (a scratch copy: the test writes /var/lib/ringzero/crash/last.txt). One QEMU/KVM guest (BIOS, MEM=6G,
SMP=8); for each KIND (default: all) it types `!fault KIND` at the prompt, checks the dump on the serial line
(registers or panic message, symbolized backtrace, context, log lines, end line, no nested fault) and that the
guest is silent afterwards, then does a warm reset (monitor system_reset) and checks that the next boot saved the
same dump to /var/lib/ringzero/crash/last.txt. Prints one PASS/FAIL line per kind; exit 1 on any FAIL."""
import os, re, shutil, socket, subprocess, sys, time

PROMPT = re.compile(r"ringzero(?:\[[^\]\n]*\])?> ")
END = "*** end of fault dump"
# per kind: what the dump's first line and body must show
WANT = {
    "pf": ["EXCEPTION vec=14 (#PF", "cr2=0xdeadb000", "fault::test"],
    "de": ["EXCEPTION vec=0 (#DE", "fault::test"],
    "ud": ["EXCEPTION vec=6 (#UD", "fault::test"],
    "gp": ["EXCEPTION vec=13 (#GP", "fault::test"],
    "panic": ["PANIC: panicked at", "fault test (!fault panic)", "core::panicking::panic_fmt", "fault::test"],
    "stack": ["EXCEPTION vec=14 (#PF", "guard page under the boot (BSP) stack", "fault::deep"],
    "runstack": ["EXCEPTION vec=14 (#PF", "guard page under the run stack", "fault::deep"],
    "locks": ["EXCEPTION vec=14 (#PF", "cr2=0xdeadb000", "Boom", "console::print"],
}
COMMON = ["backtrace (frame pointers):", "  #1 ", "context: ", "log (last 40 lines):", "all CPUs halted"]

iso, out = sys.argv[1], sys.argv[2]
kinds = sys.argv[3:] or list(WANT)
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
ser_path, mon_path = f"{out}/ser", f"{out}/mon"
cmd = ["qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-M", "q35", "-m", os.environ.get("MEM", "6G"),
       "-smp", os.environ.get("SMP", "8"), "-cdrom", iso, "-boot", "d", "-vga", "std", "-display", "none",
       "-serial", f"unix:{ser_path},server,nowait", "-monitor", f"unix:{mon_path},server,nowait",
       "-drive", f"file={os.environ['DISK']},if=none,id=disk0,format=raw", "-device", "virtio-blk-pci,drive=disk0"]
p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
t0 = time.time()


def connect(path):
    for _ in range(100):
        try:
            s = socket.socket(socket.AF_UNIX)
            s.connect(path)
            return s
        except OSError:
            time.sleep(0.1)
    sys.exit(f"no socket {path}")


ser, mon = connect(ser_path), connect(mon_path)
ser.settimeout(0.05)
mon.settimeout(0.5)
text, log = "", open(f"{out}/serial.txt", "w")


def pump():
    global text
    try:
        d = ser.recv(65536)
    except socket.timeout:
        return
    s = re.sub(r"\x1b\[[0-9;]*m", "", d.decode(errors="replace")).replace("\r", "")
    text += s
    log.write(s)
    log.flush()


def wait(cond, since, timeout):
    end = time.time() + timeout
    while time.time() < end and p.poll() is None:
        pump()
        if cond(text[since:]):
            return True
    return False


def monitor(c):
    mon.sendall((c + "\n").encode())
    time.sleep(0.5)
    r = b""
    try:
        while True:
            r += mon.recv(65536)
    except socket.timeout:
        pass
    return r.decode(errors="replace")


def send(s):
    time.sleep(0.3)
    ser.sendall((s + "\r").encode())


def prompt_after(since, timeout=600):
    return wait(lambda t: PROMPT.search(t), since, timeout)


results, prev, mark = [], None, 0
for k in kinds + [None]:
    ok = prompt_after(mark)
    boot = text[mark:]
    if not ok:
        results.append((k or "save", False, "no prompt"))
        break
    if mark == 0:
        g = re.search(r"fault: stack guard pages: .*", boot)
        results.append(("guards", bool(g and "boot stack yes, run stack yes" in g.group(0)), g.group(0) if g else "no line"))
    if prev:
        # the previous kind's dump, saved by this boot
        pk, first = prev
        saved = "crash: the previous boot stopped on a fault; its dump is in /var/lib/ringzero/crash/last.txt" in boot
        m2 = len(text)
        send("!cat /var/lib/ringzero/crash/last.txt")
        prompt_after(m2, 60)
        cat = text[m2:]
        good = saved and first in cat and END in cat
        results.append((f"{pk} saved", good, "" if good else f"boot line {saved}, first line in file {first in cat}"))
    if k is None:
        break
    m = len(text)
    send(f"!fault {k}")
    done = wait(lambda t: END in t and t.rstrip().endswith("-> halt"), m, 90)
    dump = text[m:]
    miss = [w for w in WANT[k] + COMMON if w not in dump]
    if "nested fault" in dump:
        miss.append("NESTED FAULT")
    # halted: a key gets no echo
    m3 = len(text)
    ser.sendall(b"x")
    wait(lambda t: False, m3, 3)
    if text[m3:].strip():
        miss.append("output after the dump")
    cpus = monitor("info cpus")
    open(f"{out}/{k}.txt", "w").write(dump + "\n\n[monitor info cpus]\n" + cpus)
    results.append((k, done and not miss, ", ".join(miss) if done else "no end line"))
    first = next((l.strip() for l in dump.splitlines() if "EXCEPTION vec=" in l or "PANIC:" in l), "?")
    prev, mark = (k, first), len(text)
    monitor("system_reset")

p.terminate()
p.wait(timeout=10)
bad = 0
for name, good, why in results:
    print(f"{'PASS' if good else 'FAIL'} {name} {why}")
    bad += not good
print(f"{len(results) - bad}/{len(results)} PASS in {time.time() - t0:.0f} s")
sys.exit(1 if bad else 0)
