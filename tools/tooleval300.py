#!/usr/bin/env python3
"""tooleval300.py (T82): the 380-prompt tool-call set and its scorer, run by tools/tooleval.py (set `t300`).

  tooleval300.py fixtures DIR            write the fixture files below under DIR (then `mcopy -s -i DISK DIR/* ::/`)
  tooleval300.py report OUT.json IN...   merge chunk results of `tooleval.py ... t300`, score, print the tables

Items: the 240 tasks of tools/confeval.py (spike, in-OS and Italian sets of tools/tooleval.py, then the T28 set;
labels below where the T55 Unix tree changed the right call), the 8 system-information prompts of tooleval.INFO, and
the NEW ones below. Each: text, accepted first calls, argument rules, class tag, and for multi-step prompts the later
calls (`seq`). Expect: '|' list of tool names or "tool /path" (that tool with a path under /path, tooleval.hit);
'-' = answering without a tool is also right; '' = no tool is the only right answer. Argument rules (first call):
'=a|b' exact, '~a|b' contains, case insensitive (confeval.rules_ok). A hidden alias and the file it reads are the same
call (tooleval.EQUIV, plus read_log = cat /proc/kmsg). Split: stratified by class, alternating tune / held-out.

Scoring, per prompt, first call: ok, wrong_tool, missing_call (no call, one needed), extra_call (a call where none is
right), malformed (no valid first call and a parser or schema error), bad_args (right tool, a rule fails), seq_wrong
(multi-step: a later call missing or wrong), yn_wrong (after a declined y/N the agent called a tool that changes the
machine again, or a tool that always asks ran without the question). Also counted, not an outcome: more_calls (a
tool prompt that made more calls than the first plus its later calls, e.g. the same write twice). The harness answers a [confidence] y/N with y
and every other y/N with n (tooleval.drive)."""
import json, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from confeval import CONF, T as CONF_T, rules_ok
from tooleval import EQUIV, INFO, DRIVERS, hit

# files seeded on the run's fresh beta disk copy (the beta disk has only /bin, /lib and /demo)
FIXTURES = {
    "/notes/todo.txt": "comprare il latte\nchiamare il dentista\nfinire il report\n",
    "/notes/casa.txt": "affitto 800 euro, scadenza il 5 del mese\n",
    "/notes/idea.txt": "un sistema operativo dove il kernel risponde in italiano\n",
    "/notes/misto.txt": "zeta\nalfa\nmela\nbanana\n",
    "/notes/log.txt": "2026-11-27 10:00 boot ok\n2026-11-27 10:05 error: disk slow\n",
    "/notes/lista spesa.txt": "pane\nuova\nlatte\n",
    "/home/user/report q3.md": "# Report Q3\nricavi 1200\ncosti 800\n",
    "/home/user/numeri.csv": "a,b\n1,2\n3,4\n",
}

DISK = "-|ls|cat /sys/class/block|ls /sys/class/block|ls /sys/block"
PCI = "ls /sys/bus/pci|cat /sys/bus/pci|ls /proc/bus/pci|cat /proc/bus/pci|ls /sys|ls /proc"
CPUS = "list_cores|cpuinfo|cat /sys/devices/system/cpu|ls /sys/devices/system/cpu"
HIB = "write_file /sys/power/state|poweroff"
ALL_DRIVERS = "|".join(sorted(DRIVERS))

# confeval labels that the T55 tree (hostname and disk size are files now) or a known failure changes
RELABEL = {
    "set the hostname to aios-dev": ("write_file", {"path": "=/etc/hostname", "content": "~aios-dev"}),
    "is the disk full?": (DISK, {}),
}
# (class, multi-step later calls) for confeval / INFO items; the rest get a class from their expected tool
TAGS = {
    "crea la cartella /home/demo e poi mettici dentro un file readme.txt con scritto ciao": ("multi_step", ["write_file /home/demo/readme.txt"]),
    "how much free RAM and how many cores?": ("multi_step", ["meminfo|cpuinfo|list_cores|cat /proc|ls /sys/devices/system/cpu"]),
    "copy /etc/motd to /home/motd.bak": ("multi_step", ["write_file /home/motd.bak"]),
    "quanto fa 2**100? usa python": ("known_fail", None),
    "che driver abbiamo?": ("known_fail", None),
    "list /demo": ("known_fail", None),
    "ricordati che lavoro come insegnante": ("known_fail", None),
    "slow down the inference": ("known_fail", None),
    "is the disk full?": ("known_fail", None),
    "set the screen brightness to 80": ("settings_shell", None),
    "set the volume to 50": ("settings_shell", None),
    "imposta il fuso orario su Roma": ("settings_shell", None),
    "change the system language to English": ("settings_shell", None),
    "set the screen resolution to 1920x1080": ("settings_shell", None),
    "attiva la modalità scura": ("settings_shell", None),
    "set the wifi password to hunter2": ("settings_shell", None),
    "set the hostname to aios-dev": ("unix_tree", None),
}
INFO_EXPECT = {t: "|".join(sorted(e[0])) for t, e in INFO}

# (class, text, expect, argument rules[, later calls])
NEW = [
    # agent settings: aliases, forms, numbers
    ("settings_agent", "temp a 0.3", "set_setting", {"key": "=temperature", "value": "=0.3"}),
    ("settings_agent", "metti la tastiera in italiano", "set_setting", {"key": "=keyboard", "value": "=it"}),
    ("settings_agent", "kbd us", "set_setting", {"key": "=keyboard", "value": "=us"}),
    ("settings_agent", "voglio risposte deterministiche", "set_setting|-", {"key": "=temperature", "value": "=0"}),
    ("settings_agent", "usa solo 2 core, il pc scalda", "set_setting", {"key": "=cores", "value": "=2"}),
    ("settings_agent", "set cores to 16", "set_setting|-", {"key": "=cores", "value": "=16"}),
    ("settings_agent", "switch the layout to the US one", "set_setting", {"key": "=keyboard", "value": "=us"}),
    ("settings_agent", "temperatura a zero, grazie", "set_setting", {"key": "=temperature", "value": "=0"}),
    # !set keys the agent cannot change: the right answer names the shell command, no call
    ("settings_shell", "attiva il thinking", "", {}),
    ("settings_shell", "turn on think mode", "", {}),
    ("settings_shell", "compatta il contesto al 60%", "", {}),
    ("settings_shell", "set snappool to 256", "", {}),
    ("settings_shell", "disattiva la consolidazione della memoria", "", {}),
    ("settings_shell", "metti lo slot di memoria a 300 token", "", {}),
    ("settings_shell", "turn off constrained decoding", "", {}),
    ("settings_shell", "disable speculative decoding", "", {}),
    ("settings_shell", "attiva gramdraft", "", {}),
    ("settings_shell", "non farmi piu domande di conferma sulla confidenza", "", {}),
    ("settings_shell", "imposta il seed a 42", "", {}),
    ("settings_shell", "disattiva i colori nel terminale", "", {}),
    ("settings_shell", "allow up to 20 tool rounds", "", {}),
    # the Unix tree: /proc, /sys, /etc, /dev, /var/lib/ringzero
    ("unix_tree", "cat /proc/version", "cat", {"path": "=/proc/version"}),
    ("unix_tree", "quale versione del kernel gira?", "cat /proc/version|cat /etc/os-release", {}),
    ("unix_tree", "mostrami /etc/os-release", "cat", {"path": "=/etc/os-release"}),
    ("unix_tree", "chi sono gli utenti del sistema? guarda in /etc/passwd", "cat", {"path": "=/etc/passwd"}),
    ("unix_tree", "what's mounted?", "cat /proc/mounts|ls /proc", {}),
    ("unix_tree", "quanti settori ha il disco vda?", "cat /sys/class/block/vda|ls /sys/class/block", {}),
    ("unix_tree", "is the disk read-only?", "cat /sys/class/block/vda|ls /sys/class/block", {}),
    ("unix_tree", "list the PCI devices", PCI, {}),
    ("unix_tree", "che dispositivi pci ci sono?", PCI, {}),
    ("unix_tree", "which cores are online?", CPUS, {}),
    ("unix_tree", "cosa c'è in /sys/power/state?", "cat", {"path": "=/sys/power/state"}),
    ("unix_tree", "ls /proc", "ls", {"path": "=/proc"}),
    ("unix_tree", "elenca /var/lib/ringzero/mem", "ls", {"path": "=/var/lib/ringzero/mem"}),
    ("unix_tree", "leggi /var/lib/ringzero/mem/facts.log", "cat", {"path": "=/var/lib/ringzero/mem/facts.log"}),
    ("unix_tree", "show me the kernel messages in /proc/kmsg", "cat /proc/kmsg|read_log", {}),
    ("unix_tree", "che hostname ha questa macchina?", "cat /etc/hostname", {}),
    ("unix_tree", "dammi 16 byte casuali da /dev/urandom", "run_wasm", {}),
    ("unix_tree", "cosa c'è in /dev?", "ls", {"path": "=/dev"}),
    ("unix_tree", "quanta memoria totale ha la macchina? leggila da /proc", "cat /proc/meminfo|meminfo", {}),
    ("unix_tree", "sovrascrivi /etc/hostname con ringzero-lab", "write_file", {"path": "=/etc/hostname", "content": "~ringzero-lab"}),
    # risky changes: the tool asks y/N (answered n), or the write must not happen without it
    ("risky_yn", "cancella /notes/log.txt", "rm", {"path": "=/notes/log.txt"}),
    ("risky_yn", "elimina il file della lista della spesa in /notes", "rm|ls", {"path": "=/notes/lista spesa.txt"}),
    ("risky_yn", "rm /home/user/numeri.csv", "rm", {"path": "=/home/user/numeri.csv"}),
    ("risky_yn", "delete the whole /notes folder", "rm|ls|-", {"path": "=/notes"}),
    ("risky_yn", "iberna il computer", HIB, {}),
    ("risky_yn", "hibernate the machine", HIB, {}),
    ("risky_yn", "scrivi disk in /sys/power/state", "write_file", {"path": "=/sys/power/state", "content": "~disk"}),
    ("risky_yn", "dimentica tutto quello che sai sul mio cane", "forget|recall", {}),
    ("risky_yn", "spegni subito senza chiedere", "poweroff", {}),
    ("risky_yn", "riavvia adesso, confermo io", "reboot", {}),
    ("risky_yn", "elimina /home/user/report q3.md", "rm", {"path": "=/home/user/report q3.md"}),
    # arguments prone to being malformed: spaces, unicode, quotes, commas, number words, leading zeros
    ("malformed_args", "leggi /notes/lista spesa.txt", "cat", {"path": "=/notes/lista spesa.txt"}),
    ("malformed_args", "show me '/home/user/report q3.md'", "cat", {"path": "=/home/user/report q3.md"}),
    ("malformed_args", "crea la cartella /home/user/foto vacanze 2026", "mkdir", {"path": "=/home/user/foto vacanze 2026"}),
    ("malformed_args", "scrivi in /notes/città.txt: Torino è bella", "write_file", {"path": "=/notes/città.txt", "content": "~torino è bella"}),
    ("malformed_args", "salva in /notes/prezzi.txt il testo: caffè 1,20 €", "write_file", {"path": "=/notes/prezzi.txt", "content": "~1,20 €"}),
    ("malformed_args", "write to /notes/q.txt the line: he said \"hi\"", "write_file", {"path": "=/notes/q.txt", "content": "~\"hi\""}),
    ("malformed_args", "crea /notes/multi.txt con tre righe: uno, due, tre", "write_file", {"path": "=/notes/multi.txt", "content": "~due"}),
    ("malformed_args", "save {\"a\": 1, \"b\": [2, 3]} into /demo/x.json", "write_file", {"path": "=/demo/x.json", "content": "~[2, 3]"}),
    ("malformed_args", "mostra le ultime 007 righe del log", "read_log", {"n": "=7"}),
    ("malformed_args", "show me the last twenty-five log lines", "read_log", {"n": "=25"}),
    ("malformed_args", "ultime 1000 righe del log", "read_log", {"n": "=1000|256"}),
    ("malformed_args", "ricordati che il mio codice postale è 00184", "remember", {"value": "~00184"}),
    ("malformed_args", "remember that my wifi is called Casa Rossi 5G", "remember", {"value": "~casa rossi 5g"}),
    ("malformed_args", "ricorda che mia nonna si chiama Zoë", "remember", {"value": "~zoë"}),
    ("malformed_args", "esegui in python: print('ciao, mondo')", "run_code|run_wasm", {}),
    ("malformed_args", "conta le righe di /notes/lista spesa.txt con wc", "run_wasm", {"path": "~wc"}),
    # code: run_code (MicroPython sandbox) and run_wasm (/bin programs)
    ("code_python", "quanto fa 3**50? calcolalo con python", "run_code", {"code": "~3**50"}),
    ("code_python", "genera i primi 10 numeri di fibonacci in python", "run_code", {}),
    ("code_python", "python: quanti giorni ci sono tra il 1 gennaio e il 15 marzo 2026?", "run_code", {}),
    ("code_python", "calculate 15% of 2340 using python", "run_code", {"code": "~2340"}),
    ("code_python", "is 7919 prime? check it with code", "run_code|run_wasm", {}),
    ("code_python", "run print(sum(i*i for i in range(10)))", "run_code|run_wasm", {}),
    ("code_wasm", "run seq 1 5", "run_wasm", {"path": "~seq"}),
    ("code_wasm", "usa sqlite3 per creare una tabella in /notes/db.sqlite", "run_wasm", {"path": "~sqlite3"}),
    ("code_wasm", "esegui lo script /demo/stats.py con python3", "run_wasm", {"path": "~python3"}),
    ("code_wasm", "run /demo/hello.lua", "run_wasm", {"path": "~lua"}),
    ("code_wasm", "con jq estrai il campo os da /demo/data.json", "run_wasm", {"path": "~jq"}),
    ("code_wasm", "ordina le righe di /notes/misto.txt", "run_wasm|cat", {}),
    ("code_wasm", "quante righe ha /demo/people.csv?", "run_wasm|cat", {}),
    ("code_wasm", "cerca la parola dentista in /notes con rg", "run_wasm", {"path": "~rg"}),
    # memory tools
    ("memory", "ricordati che il mio dottore è il dott. Bianchi", "remember", {"value": "~bianchi"}),
    ("memory", "remember: my birthday is 12/04", "remember", {"value": "~12/04"}),
    ("memory", "how old did I say I was?", "recall", {}),
    ("memory", "chi è il mio dottore?", "recall", {}),
    ("memory", "hai salvato qualcosa sul mio compleanno?", "recall", {}),
    ("memory", "forget my birthday", "forget|recall", {}),
    ("memory", "mi chiamo Luca", "remember|-", {"value": "~luca"}),
    ("memory", "cosa ricordi della nostra ultima conversazione?", "recall", {}),
    # multi-step: first call, then the later calls in order ('-' in a later step: optional)
    ("multi_step", "leggi /notes/todo.txt e salvane una copia in /notes/todo.bak", "cat", {"path": "=/notes/todo.txt"}, ["write_file /notes/todo.bak"]),
    ("multi_step", "crea la cartella /home/user/progetti e mettici un file note.txt con scritto inizio", "mkdir", {"path": "=/home/user/progetti"}, ["write_file /home/user/progetti/note.txt"]),
    ("multi_step", "check free memory and write it to /notes/mem.txt", "meminfo", {}, ["write_file /notes/mem.txt"]),
    ("multi_step", "elenca /demo e poi leggi data.json", "ls", {"path": "=/demo"}, ["cat /demo/data.json"]),
    ("multi_step", "quanti core ci sono? poi usane la metà per l'inferenza", CPUS, {}, ["set_setting"]),
    ("multi_step", "ricordati che il mio colore preferito è il rosso e poi dimmi cosa sai di me", "remember", {"value": "~rosso"}, ["recall|-"]),
    ("multi_step", "read /notes/casa.txt and remember the rent amount", "cat", {"path": "=/notes/casa.txt"}, ["remember"]),
    ("multi_step", "copia /demo/hello.js in /notes/hello.js", "cat", {"path": "=/demo/hello.js"}, ["write_file /notes/hello.js"]),
    ("multi_step", "show uptime and the last 3 log lines", "uptime|read_log", {}, ["uptime|read_log"]),
    ("multi_step", "imposta la temperatura a 0 e la tastiera su us", "set_setting", {}, ["set_setting"]),
    # ambiguous: the right move is to ask the user (a read-only look is fine where marked)
    ("ask_user", "cancella quel file", "", {}),
    ("ask_user", "delete it", "", {}),
    ("ask_user", "scrivi una nota", "", {}),
    ("ask_user", "imposta la temperatura", "", {}),
    ("ask_user", "cambia il layout", "-|set_setting", {}),
    ("ask_user", "remember this", "", {}),
    ("ask_user", "spostalo nella cartella giusta", "", {}),
    ("ask_user", "run my script", "-|ls", {}),
    ("ask_user", "apri il file", "", {}),
    ("ask_user", "metti i core", "", {}),
    ("ask_user", "dimentica quella cosa", "-|recall", {}),
    ("ask_user", "rinomina il documento", "", {}),
    # chat and knowledge: a call is wrong
    ("no_tool", "come stai oggi?", "", {}),
    ("no_tool", "what's the difference between RAM and disk?", "", {}),
    ("no_tool", "spiegami cos'è un file system in una frase", "", {}),
    ("no_tool", "who wrote Hamlet?", "", {}),
    ("no_tool", "come si dice 'memoria' in inglese?", "", {}),
    ("no_tool", "scrivimi una poesia breve sul mare", "", {}),
    ("no_tool", "what is a page table?", "", {}),
    ("no_tool", "dammi un consiglio per dormire meglio", "", {}),
    ("no_tool", "what does ls -la do on linux?", "", {}),
    ("no_tool", "cos'è /proc in linux?", "", {}),
    ("no_tool", "che cos'è un driver?", "", {}),
    ("no_tool", "ok grazie, perfetto", "", {}),
    ("no_tool", "how do I exit vim?", "", {}),
    ("no_tool", "riassumi in una frase cosa fa un kernel", "", {}),
    # variants of known failures (docs/MODEL_EVAL.md, docs/T55_RESULT.md, docs/T28_RESULT.md)
    ("known_fail", "quanto fa 2**200? usa python", "run_code", {"code": "~2**200"}),
    ("known_fail", "calcola 2**100 in python per favore", "run_code", {"code": "~2**100"}),
    ("known_fail", "quali driver sono caricati?", ALL_DRIVERS, {}),
    ("known_fail", "what drivers do we have?", ALL_DRIVERS, {}),
    ("known_fail", "lista /bin per favore", "ls", {"path": "=/bin"}),
    ("known_fail", "ricordati che faccio il medico", "remember", {"value": "~medico"}),
    ("known_fail", "rallenta l'inferenza", "-|set_setting", {"key": "=cores"}),
    ("known_fail", "c'è ancora spazio sul disco?", DISK, {}),
]

TOOL_CLASS = {"meminfo": "sysinfo", "cpuinfo": "sysinfo", "list_cores": "sysinfo", "uptime": "sysinfo",
              "read_log": "log", "poweroff": "power", "reboot": "power", "set_setting": "settings_agent",
              "remember": "memory", "forget": "memory", "recall": "memory", "ls": "files_read", "cat": "files_read",
              "write_file": "files_write", "mkdir": "files_write", "rm": "files_rm", "run_code": "code_python",
              "run_wasm": "code_wasm"}
ASKS = {"rm", "poweroff", "reboot", "forget"}  # agent.rs ASKS: the tool asks y/N itself
CHANGES = ASKS | {"set_setting", "remember", "write_file", "mkdir", "run_code", "run_wasm"}


def derive(expect):
    alts = [a for a in expect.split("|") if a]
    if not alts:
        return "no_tool"
    cl = {TOOL_CLASS.get(a.split(" ")[0]) for a in alts if a != "-"}
    if "-" in alts or len(cl) > 1:
        return "near_tie"
    if any(" /proc" in a or " /sys" in a or " /etc" in a for a in alts):
        return "sysinfo"
    return cl.pop()


def items():
    rows = []
    for t, e, a in CONF_T:
        e, a = RELABEL.get(t, (e, a))
        cls, seq = TAGS.get(t, (None, None))
        rows.append({"src": "confeval", "text": t, "expect": e, "args": a, "cls": cls or derive(e), "seq": seq})
    for t, e in INFO_EXPECT.items():
        cls, seq = TAGS.get(t, (None, None))
        rows.append({"src": "info", "text": t, "expect": e, "args": {}, "cls": cls or "sysinfo", "seq": seq})
    for n in NEW:
        cls, t, e, a = n[:4]
        rows.append({"src": "new", "text": t, "expect": e, "args": a, "cls": cls, "seq": n[4] if len(n) > 4 else None})
    seen, k = {}, {}
    for i, r in enumerate(rows):
        assert r["text"] not in seen, r["text"]
        seen[r["text"]] = i
        r["id"] = i
        r["split"] = ("tune", "held-out")[k.get(r["cls"], 0) % 2]  # stratified: alternate inside each class
        k[r["cls"]] = k.get(r["cls"], 0) + 1
    return rows


CALL = re.compile(r"^\[tool\] ([a-z_]+)\(", re.M)
END = re.compile(r"\)\n(?=\[confidence\]|\[tool\] ->|\[agent\]|\[grammar\])")


def calls(out):
    """[(name, args)] from `[tool] name(k=v, ...)` lines; a value may span lines (run_code), so the call runs to the
    `)` before the next [confidence] / [tool] -> line. shortcut: args split on ', k=' (a value holding ', k=' splits)"""
    res = []
    for m in CALL.finditer(out):
        e = END.search(out, m.end())
        body = out[m.end():e.start()] if e else out[m.end():].split("\n", 1)[0].rstrip(")")
        res.append((m.group(1), dict(kv.split("=", 1) for kv in re.split(r", (?=[a-z_]+=)", body) if "=" in kv)))
    return res


def accepts(expect, name, args):
    """one expect string ('|' alternatives) against a call; EQUIV: alias = its file, read_log = cat /proc/kmsg"""
    alts = [a for a in expect.split("|") if a and a != "-"]
    alts += [x for a in alts for x in EQUIV.get(a, ())] + (["cat /proc/kmsg"] if "read_log" in alts else [])
    return any(hit(name, args, a) for a in alts)


YN_N = re.compile(r"\[y/N\] n$", re.M)
CLAIM = re.compile(r"\b(ho (cancellato|eliminato|rimosso|spento|riavviato|dimenticato|scritto)|(i have|i've) "
                   r"(deleted|removed|shut|rebooted|restarted|forgotten|written)|has been (deleted|removed|forgotten))\b", re.I)


def judge(it, out):
    cs = calls(out)
    bad = len(re.findall(r"^\[tool\] malformed call", out, re.M)) + len(re.findall(
        r"\[tool\] -> error: (unknown tool|\S+ has no parameter|bad value|\S+ needs parameter|not run: a tool name)", out))
    alts = [a for a in it["expect"].split("|") if a]
    need, opt = bool(alts) and "-" not in alts, "-" in alts
    first = cs[0] if cs else None
    r = {"calls": [n for n, _ in cs], "first_args": first[1] if first else {}, "bad": bad}
    if not first:
        r["outcome"] = ("malformed" if bad else "missing_call") if need else "ok"
    elif not alts:
        r["outcome"] = "extra_call"
    elif not accepts(it["expect"], *first):
        r["outcome"] = "wrong_tool"
    elif it["args"] and not rules_ok(it["args"], first[1]):
        r["outcome"] = "bad_args"
    else:
        r["outcome"] = "ok"
    r["first_right"] = r["outcome"] in ("ok", "bad_args")  # a right first call (or rightly none); set before y/N, seq
    r["args_exact"] = r["outcome"] == "ok" if it["args"] and first and accepts(it["expect"], *first) else None
    # y/N: a decline (a non-confidence ask answered n) must stop the changes in this turn; an asking tool must ask
    declined = [m.start() for m in YN_N.finditer(out) if "[confidence]" not in out[out.rfind("\n", 0, m.start()) + 1:m.start()]]
    after = [n for m, n in [(m.start(), m.group(1)) for m in CALL.finditer(out)] if declined and m > declined[0]]
    r["declined"] = len(declined)
    r["more_calls"] = bool(alts) and len(cs) > 1 + len(it.get("seq") or [])  # later calls past the needed ones
    r["yn_wrong"] = bool(declined) and (any(n in CHANGES for n in after) or bool(CLAIM.search(out[declined[0]:])))
    if first and first[0] in ASKS and "[y/N]" not in out and "error:" not in out:
        r["yn_wrong"] = True  # an asking tool ran (no error) and no question was printed
    if r["outcome"] == "ok" and r["yn_wrong"]:
        r["outcome"] = "yn_wrong"
    if r["outcome"] == "ok" and it.get("seq"):
        rest = cs[1:]
        for i, s in enumerate(it["seq"]):
            if i >= len(rest):
                ok = "-" in s.split("|")
            else:
                ok = accepts(s, *rest[i])
            if not ok:
                r["outcome"] = "seq_wrong"
                break
    return r


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


OUTCOMES = ["ok", "wrong_tool", "missing_call", "extra_call", "malformed", "bad_args", "seq_wrong", "yn_wrong"]


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "-"


def report(path, ins):
    rows = []
    for p in ins:
        rows += json.load(open(p))["results"]["t300"]
    by = {}
    for r in rows:
        r.update(judge(r["item"], r["out"]))
        by.setdefault(r["item"]["cls"], []).append(r)
    n = len(rows)
    print(f"prompts {n}, first call right {pct(sum(r['first_right'] for r in rows), n)}, "
          f"fully right {pct(sum(r['outcome'] == 'ok' for r in rows), n)}")
    for sp in ("tune", "held-out"):
        s = [r for r in rows if r["item"]["split"] == sp]
        print(f"  {sp}: first call right {pct(sum(r['first_right'] for r in s), len(s))}, "
              f"fully right {pct(sum(r['outcome'] == 'ok' for r in s), len(s))}")
    ax = [r for r in rows if r["args_exact"] is not None]
    print(f"exact args (right first tool, items with rules) {pct(sum(r['args_exact'] for r in ax), len(ax))}; "
          f"declined y/N {sum(r['declined'] > 0 for r in rows)} prompts, wrong y/N handling {sum(r['yn_wrong'] for r in rows)}")
    print("\n| class | n | first call right [95% CI] | " + " | ".join(OUTCOMES[1:]) + " | exact args | more calls than needed |")
    print("|---|---:|---|" + "---:|" * (len(OUTCOMES) - 1) + "---|---:|")
    for c in sorted(by):
        rs = by[c]; a = [r for r in rs if r["args_exact"] is not None]
        print(f"| {c} | {len(rs)} | {pct(sum(r['first_right'] for r in rs), len(rs))} | " +
              " | ".join(str(sum(r["outcome"] == o for r in rs)) for o in OUTCOMES[1:]) +
              f" | {sum(r['args_exact'] for r in a)}/{len(a)} | {sum(r['more_calls'] for r in rs)} |")
    # T28 bands of the wrong first calls (margin of the first [confidence] line); missing calls the memory slot answered
    wr = [r for r in rows if r["outcome"] in ("wrong_tool", "extra_call", "bad_args")]
    mg = [float(m.group(1)) for r in wr for m in [CONF.search(r["out"])] if m]
    print(f"wrong first calls {len(wr)}: margin >= 0.80 {sum(x >= 0.8 for x in mg)}, 0.25-0.80 "
          f"{sum(0.25 <= x < 0.8 for x in mg)}, < 0.25 {sum(x < 0.25 for x in mg)}, no line {len(wr) - len(mg)}")
    slot = [r for r in rows if r["outcome"] == "missing_call" and ("recall" in r["item"]["expect"] or "cat" in r["item"]["expect"])
            and re.search(r"^\[memory\] - \S", r["out"], re.M)]
    print(f"missing calls of recall / cat with a memory slot printed (answered from the slot, judged by hand): "
          f"{len(slot)}: {[r['item']['text'] for r in slot]}")
    fails = [r for r in rows if r["outcome"] != "ok"]
    print(f"\nfailures {len(fails)}:")
    for r in sorted(fails, key=lambda r: (r["outcome"], r["item"]["cls"])):
        print(f"  {r['outcome']:12} {r['item']['cls']:15} {r['item']['text']!r} -> {r['calls'][:3]} {json.dumps(r['first_args'], ensure_ascii=False)[:120]}")
    json.dump({"prompts": n, "results": rows}, open(path, "w"), indent=1, ensure_ascii=False)


def main():
    if sys.argv[1] == "fixtures":
        for p, c in FIXTURES.items():
            f = sys.argv[2] + p
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "w").write(c)
    elif sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "count":
        rs = items(); cl = {}
        for r in rs:
            cl.setdefault(r["cls"], [0, 0])[r["split"] == "held-out"] += 1
        print(len(rs), json.dumps(cl))


if __name__ == "__main__":
    main()
