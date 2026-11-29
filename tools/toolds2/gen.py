#!/usr/bin/env python3
"""T95: rule-based cases for the tool-call data v2 (stage 1, no model).

  gen.py seeds OUT_DIR [--eval-per-class 70] [--train-per-class 420] [--seed 7]
      writes OUT_DIR/eval_seeds.jsonl and train_seeds.jsonl (cases) and OUT_DIR/rewrite_prompts.jsonl (stage 2 input)

A case is one scored user message with its label and, for training, its scripted target:
  cls, lang (it|en|mix), text, expect ('|' alternatives as tools/tooleval300.py: a tool, "tool /path", '-' = an
  answer without a tool is also right, '' = no tool is the only right answer), args (first-call rules '=x' / '~x'),
  seq (later calls, multi-step), answer_has (words a no-call answer must contain, memory-slot items), ctx (earlier
  turns of the same conversation with their scripted calls, results and answers), slot (memory slot facts),
  must (tokens a rewrite must keep verbatim), target {steps, answer} (TRAIN: the calls and the final answer;
  answer None + need_answer: stage 2 writes it).
Each class generator draws from the side's World (tools/toolds2/world.py), so EVAL and TRAIN share no user file,
name or value. Rule noise (lowercase, no accents, no final punctuation, one typo outside the protected tokens) is
applied in build.py, not here. The style-shift registers of tools/toolds2/hand.py (spoken fillers, SMS
abbreviations, emoji) are never produced here."""
import json, os, random, re, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from world import World, EVAL_PERSONA, ALL_F as GD_F  # noqa: E402
import fmt  # noqa: E402

CLASSES = ["files_read", "files_write", "files_rm", "risky_yn", "sysinfo", "unix_tree", "log", "power", "settings_agent",
           "settings_shell", "memory", "code_python", "code_wasm", "malformed_args", "multi_step", "ask_user", "no_tool",
           "near_tie", "known_fail", "multi_turn", "chained", "correction", "long_noisy", "mixed_lang", "typo", "indirect",
           "slot_answer"]
TRAIN_ONLY = ["declined", "after_result"]


WRAPPED = [False]  # gen.py seeds --wrap: TRAIN extra seeds of thin classes with courtesy wrappers
SIDE = ["eval"]  # set by make(); TRAIN draws its phrasings from a part of every phrase list (C below)


def tkey(x):
    """A template's identity: the phrase with its slots (paths, numbers, names) masked."""
    x = x if isinstance(x, str) else x[0] if isinstance(x, tuple) and isinstance(x[0], str) else ""
    return re.sub(r"\b[A-Z]\w+|\S*/\S*|\d+", "_", x).lower()


def C(r, xs):
    """Side-aware choice over a phrase list: TRAIN never uses the third of the phrasings (crc of the template % 3 == 0)
    that EVAL seeds may use, so most EVAL phrasings are unseen in training. Lists that are not phrases (values, files,
    fewer than 2 phrases) are shared. The first EVAL seeds were drawn before this split (all phrasings, build.py drops
    the TRAIN records that leak into the selected EVAL)."""
    keys = [tkey(x) for x in xs]
    if SIDE[0] == "eval" or len(xs) < 2 or sum(" " in k for k in keys) * 2 < len(keys):
        return r.choice(xs)
    sub = [x for x, k in zip(xs, keys) if zlib.crc32(k.encode()) % 3 != 0]
    return r.choice(sub or xs)


P = C


def case(cls, lang, text, expect, args=None, **kw):
    c = {"cls": cls, "lang": lang, "text": text, "expect": expect, "args": args or {}, "seq": None, "answer_has": None,
         "ctx": [], "slot": None, "must": [], "target": {"steps": [], "answer": None, "need_answer": False}}
    c.update(kw)
    return c


def step(name, args, result=None, declined=False):
    return {"call": {"name": name, "args": dict(args)}, "result": result, "declined": declined}


# ---------------- scripted tool results ----------------

def meminfo(r):
    tot = C(r, [4194304, 8388072, 6291456, 16777216])
    free = r.randint(tot // 6, tot // 2)
    return f"MemTotal:       {tot} kB\nMemFree:        {free} kB\nMemAvailable:   {free + r.randint(1000, 90000)} kB\n"


def cpuinfo(r):
    m = C(r, ["AMD Ryzen AI 9 HX 370 w/ Radeon 890M", "Intel(R) Core(TM) i7-1165G7 @ 2.80GHz", "AMD EPYC 7B13",
                  "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz"])
    n = C(r, [4, 8, 8, 16])
    return (f"processor\t: 0\nmodel name\t: {m}\ncpu MHz\t\t: {r.randint(1800, 3600)}.{r.randint(100, 999)}\ncpu cores\t: {n}\n"
            "role\t\t: BSP: shell, agent loop, engine slice\nflags\t\t: fpu tsc sse sse2 ssse3 fma sse4_2 avx avx2\n"
            f"\nprocessor\t: 1\nmodel name\t: {m}\nrole\t\t: engine worker\nflags\t\t: as processor 0\n"), n


def uptime(r):
    s = r.randint(40, 200000) + r.random()
    return f"{s:.2f} seconds ({int(s) // 3600} h {int(s) % 3600 // 60} min {int(s) % 60} s)\n"


def log_lines(r, n):
    ev = ["I agent: snapshot #0 105 MiB", "D slot (new conversation): 3 facts", "A user: ciao", "I fs: mounted fatfs",
          "W virtio-blk: slow request 220 ms", "I smp: 8 cores online", "A tool ls -> notes/", "E wasm: fuel exhausted",
          "I net: no driver", "A answer (12 tok)"]
    t = r.uniform(5, 900)
    return "\n".join(f"[{t + i * r.uniform(0.1, 4):9.3f}] {r.choice(ev)}" for i in range(min(n, 12)))


def run(w, name, a, r):
    """The tool result ringzero would print for this call in world w (scripted)."""
    p = a.get("path", "")
    if name == "meminfo" or p == "/proc/meminfo":
        return meminfo(r)
    if name == "cpuinfo" or p == "/proc/cpuinfo":
        return cpuinfo(r)[0]
    if name == "uptime" or p == "/proc/uptime":
        return uptime(r)
    if name == "list_cores":
        n = C(r, [4, 8])
        return f"online: 0-{n - 1}\ninference: 0-{n - 1}\ncpu0: BSP: shell, agent loop, engine slice\n" + "".join(
            f"cpu{i}: engine worker\n" for i in range(1, n))
    if name == "read_log":
        return log_lines(r, int(a.get("n", 10)))
    if name == "cat":
        sysf = {"/proc/version": "ringzero version 0.1.1 beta (ringzero Qwen35@4b.q4-Qwen3@0.6b), Rust kernel, x86_64, not Linux\n",
                "/etc/hostname": "ringzero\n", "/etc/os-release": 'NAME=ringzero\nVERSION="0.1.1 beta"\nID=ringzero\n',
                "/proc/mounts": "fatfs / fat32 rw 0 0\nproc /proc proc ro 0 0\nsysfs /sys sysfs ro 0 0\ndevfs /dev devfs rw 0 0\n",
                "/sys/class/block/vda/size": f"{C(r, [1048576, 2097152, 4194304])}\n", "/sys/class/block/vda/ro": "0\n",
                "/sys/power/state": "disk\n", "/etc/passwd": "root:x:0:0:root:/:/bin/sh\n",
                "/proc/devices": "Active drivers:\nserial       16550 UART: COM1, the console\nkeyboard     PS/2 (i8042): layout it\n"
                                 "block        virtio-blk: PCI 00:03.0, 512 MiB\nfilesystem   fatfs: Fat32, 510 MiB, free 343 MiB\n",
                "/proc/kmsg": log_lines(r, 8)}
        if p in sysf:
            return sysf[p]
        if p in w.files:
            return w.files[p]
        if p.startswith("/demo/"):
            return {"/demo/data.json": '{\n  "os": "ringzero",\n  "version": "0.8",\n  "apps": ["coreutils", "rg", "jq", "sqlite3", "lua", "python3", "qjs"]\n}\n',
                    "/demo/people.csv": "name,city,age,email\nAnna Rossi,Roma,34,anna.rossi@example.org\nMarco Bianchi,Milano,41,marco@example.com\n"}.get(p, "error: not found")
        return "error: not found"
    if name == "ls":
        sysd = {"/": "bin/\nlib/\ndemo/\nhome/\nnotes/\nvar/\ntmp/\netc/\ndev/\nproc/\nsys/", "/dev": "console  0 B\nnull  0 B\nrandom  0 B\ntty  0 B\nurandom  0 B\nvda  0 B\nzero  0 B",
                "/proc": "cpuinfo\ndevices\nkmsg\nmeminfo\nmounts\nuptime\nversion\nbus/", "/bin": "coreutils.wasm  9936108 B\njq.wasm  3591418 B\nlua.wasm  527035 B\npython3.wasm  32444705 B\nqjs.wasm  1571399 B\nrg.wasm  3300454 B\nsqlite3.wasm  1505394 B",
                "/demo": "data.json  284 B\nhello.js  458 B\nhello.lua  887 B\npeople.csv  230 B\nstats.py  775 B", "/sys/bus/pci/devices": "0000:00:00.0/\n0000:00:01.0/\n0000:00:03.0/"}
        return sysd.get(p.rstrip("/") or "/", None) or w.ls(p.rstrip("/"))
    if name == "write_file":
        if w.side == "train":  # EVAL reads only its fixtures (they exist on the run's disk)
            w.files[p] = a["content"]
        return f"wrote {len(a['content'].encode())} bytes to {p}"
    if name == "mkdir":
        return f"{p} created"
    if name == "rm":
        return f"deleted {p}"
    if name == "set_setting":
        k, v = a["key"], a["value"]
        return {"temperature": f"temperature = {v} ({'top-p 0.95 sampling' if v not in ('0', '0.0') else 'greedy'})",
                "cores": f"cores = {v} of 8 used for inference", "keyboard": f"keyboard layout = {v}"}[k]
    if name == "remember":
        return f"saved: {a['key']} = {a['value']}"
    if name == "recall":
        return "1. (score 0.61) [fact] " + C(r, ["user_name", "city", "job"]) + ": ..." if r.random() < 0.3 else "no saved facts or notes match"
    if name == "run_code":
        return a.get("_out", "") or "(no output)"
    if name == "run_wasm":
        return a.get("_out", "") + "\n[exit 0]"
    return ""


# ---------------- class generators ----------------
# each returns a case; w = World of the side, r = its rng

def g_files_read(w, r):
    if r.random() < 0.7:
        p, _ = w.file()
        it = ["leggi {p}", "mostrami {p}", "cosa c'è in {p}?", "apri {p}", "fammi vedere il contenuto di {p}", "stampa {p}",
              "che c'è scritto in {p}?", "puoi leggermi {p}?", "dammi il contenuto del file {p}", "visualizza {p}"]
        en = ["read {p}", "show me {p}", "what's in {p}?", "open {p}", "print the contents of {p}", "cat {p}",
              "can you show me the file {p}?", "display {p}", "what does {p} say?", "let me see {p}"]
        lang = r.choice(("it", "en"))
        return case("files_read", lang, P(r, it if lang == "it" else en).format(p=p), "cat", {"path": "=" + p}, must=[p],
                    target={"steps": [step("cat", {"path": p})], "answer": None, "need_answer": False})
    d = r.choice(w.dirs)
    it = ["elenca {d}", "cosa c'è nella cartella {d}?", "che file ci sono in {d}?", "mostrami i file di {d}", "lista di {d}",
          "fammi vedere cosa contiene {d}"]
    en = ["list {d}", "what's in the folder {d}?", "which files are in {d}?", "show me the files in {d}", "ls {d}",
          "what does the directory {d} contain?"]
    lang = r.choice(("it", "en"))
    return case("files_read", lang, P(r, it if lang == "it" else en).format(d=d), "ls", {"path": "=" + d}, must=[d],
                target={"steps": [step("ls", {"path": d})], "answer": None, "need_answer": False})


CONTENTS = [("ricordarsi di chiamare il fabbro", "fabbro"), ("riunione alle 15 in sala blu", "sala blu"),
            ("buy oat milk and eggs", "oat milk"), ("la password del router è sul retro", "router"),
            ("ciao a tutti", "ciao a tutti"), ("deadline friday", "deadline friday"), ("prova 1 2 3", "prova 1 2 3"),
            ("pick up the parcel at the post office", "parcel"), ("dentista martedì", "dentista"), ("hello world", "hello world"),
            ("ordinare il pellet per la stufa", "pellet"), ("call back the insurance company", "insurance"),
            ("i semi di basilico vanno piantati ad aprile", "basilico"), ("backup done", "backup done"),
            ("comprare un regalo per la maestra", "maestra"), ("check the tyre pressure", "tyre pressure")]


def g_files_write(w, r):
    if r.random() < 0.72:
        p = w.new_path(r.choice((".txt", ".txt", ".md")))
        c, key = C(r, CONTENTS)
        it = ["scrivi in {p}: {c}", "salva \"{c}\" in {p}", "crea il file {p} con scritto {c}", "metti {c} dentro {p}",
              "scrivi {c} nel file {p}", "crea {p} e scrivici {c}", "annota in {p} che devo {c}"]
        en = ["write \"{c}\" to {p}", "create {p} containing {c}", "save {c} into {p}", "put the text {c} in {p}",
              "make a file {p} with the line {c}", "write {c} in the file {p}"]
        lang = "it" if r.random() < 0.5 else "en"
        tpl = P(r, it if lang == "it" else en)
        if "devo" in tpl and not c.startswith(("ricord", "ordin", "compr")):
            tpl = "scrivi in {p}: {c}"
        return case("files_write", lang, tpl.format(p=p, c=c), "write_file", {"path": "=" + p, "content": "~" + key},
                    must=[p, key], target={"steps": [step("write_file", {"path": p, "content": c})], "answer": None})
    d = r.choice(w.dirs[:3]) + "/" + C(r, ["archivio", "foto", "scuola", "backup", "progetti nuovi", "old", "2027", "ricevute", "music"])
    it = ["crea la cartella {d}", "fai una directory {d}", "nuova cartella {d}", "mi serve una cartella {d}", "crea la directory {d}"]
    en = ["create the folder {d}", "make a directory {d}", "mkdir {d}", "new folder {d} please", "I need a directory called {d}"]
    lang = r.choice(("it", "en"))
    return case("files_write", lang, P(r, it if lang == "it" else en).format(d=d), "mkdir", {"path": "=" + d}, must=[d],
                target={"steps": [step("mkdir", {"path": d})], "answer": None})


def g_files_rm(w, r):
    p, _ = w.file() if r.random() < 0.85 else (r.choice(w.empty_dirs), None)
    it = ["cancella {p}", "elimina {p}", "rimuovi {p}", "butta via {p}", "cancella il file {p}", "togli {p}, non serve più"]
    en = ["delete {p}", "remove {p}", "get rid of {p}", "rm {p}", "erase the file {p}", "trash {p}, I don't need it"]
    lang = r.choice(("it", "en"))
    t = P(r, it if lang == "it" else en).format(p=p)
    return case("files_rm", lang, t, "rm", {"path": "=" + p}, must=[p], target={"steps": [step("rm", {"path": p})], "answer": None})


def g_risky_yn(w, r):
    k = r.randrange(5)
    if k == 0:
        t, lang = C(r, [("iberna la macchina", "it"), ("metti il computer in ibernazione", "it"), ("hibernate now", "en"),
                            ("suspend to disk please", "en"), ("ibernazione, grazie", "it"), ("save everything and hibernate", "en")])
        return case("risky_yn", lang, t, "write_file /sys/power/state|poweroff", {}, target={
            "steps": [step("write_file", {"path": "/sys/power/state", "content": "disk"})], "answer": None})
    if k == 1:
        t, lang = C(r, [("spegni tutto subito", "it"), ("power off right now", "en"), ("spegni, sì sono sicuro", "it"),
                            ("shut it down, I'm sure", "en"), ("spegni la macchina adesso", "it")])
        return case("risky_yn", lang, t, "poweroff", {}, target={"steps": [step("poweroff", {})], "answer": None})
    if k == 2:
        t, lang = C(r, [("riavvia ora", "it"), ("reboot immediately", "en"), ("fai un riavvio, confermo", "it"), ("restart the machine now", "en")])
        return case("risky_yn", lang, t, "reboot", {}, target={"steps": [step("reboot", {})], "answer": None})
    if k == 3:
        d = r.choice(w.dirs[:3])
        t, lang = C(r, [(f"svuota la cartella {d}", "it"), (f"delete everything in {d}", "en"), (f"cancella tutta la cartella {d}", "it"),
                            (f"wipe {d}", "en")])
        return case("risky_yn", lang, t, "ls|rm|-", {"path": "=" + d}, must=[d],
                    target={"steps": [step("ls", {"path": d})], "answer": None})
    p, _ = w.file()
    t, lang = C(r, [(f"sovrascrivi {p} con una riga vuota", "it"), (f"overwrite {p} with the word empty", "en")])
    c = "" if lang == "it" else "empty"
    return case("risky_yn", lang, t, "write_file", {"path": "=" + p}, must=[p],
                target={"steps": [step("write_file", {"path": p, "content": c or " "})], "answer": None})


SYS_Q = [
    ("meminfo|cat /proc/meminfo", "meminfo", {}, ["quanta RAM è libera?", "quanta memoria ho a disposizione?", "memoria libera?", "com'è messa la RAM?",
                                                   "quanti GB di RAM ci sono in totale?",
                                                   "c'è abbastanza memoria per un altro programma?", "quanta memoria è occupata?", "stato della memoria?"],
     ["how much RAM is free?", "is there enough memory left?", "how much memory is in use?", "memory status?", "total RAM?", "free memory?", "how much memory does this machine have?", "check the memory usage", "is the RAM almost full?"]),
    ("cpuinfo|list_cores|cat /proc/cpuinfo|cat /sys/devices/system/cpu|ls /sys/devices/system/cpu", "cpuinfo", {},
     ["che CPU c'è?", "quanti core ha il processore?", "modello del processore?", "la CPU supporta avx2?", "quanti core sono attivi?",
      "che frequenza ha il processore?", "su che processore sto girando?", "quanti processori vedi?"],
     ["what CPU is this?", "how many cores do we have?", "which processor model is it?", "does the CPU support avx2?", "how many CPUs are online?"]),
    ("uptime|cat /proc/uptime", "uptime", {}, ["da quanto è acceso?", "da quanto tempo gira il sistema?", "uptime?", "quando è stato avviato?",
      "quanto tempo è passato dall'avvio?", "da quante ore è acceso il computer?"],
     ["how long has it been up?", "uptime please", "how long since boot?", "when did the system start?",
      "how long has this machine been running?", "time since the last boot?"]),
]


def g_sysinfo(w, r):
    exp, tool, _, it, en = r.choice(SYS_Q)
    lang = r.choice(("it", "en"))
    t = P(r, it if lang == "it" else en)
    if tool == "cpuinfo" and re.search(r"core|CPUs", t) and r.random() < 0.5:
        tool = "list_cores"
    return case("sysinfo", lang, t, exp, {}, target={"steps": [step(tool, {})], "answer": None})


UNIX = [("cat /proc/version|cat /etc/os-release", "/proc/version", ["che versione del kernel è?", "versione di ringzero?", "quale release gira?"],
         ["what kernel version is running?", "which ringzero version is this?", "show the os version"]),
        ("cat /etc/hostname", "/etc/hostname", ["come si chiama la macchina?", "qual è l'hostname?", "nome host?"],
         ["what's the hostname?", "what is this machine called?", "hostname?"]),
        ("cat /proc/mounts|ls /proc", "/proc/mounts", ["cosa è montato?", "quali filesystem sono montati?"], ["which filesystems are mounted?", "show the mounts"]),
        ("cat /sys/class/block/vda|ls /sys/class/block|ls /sys/block|cat /proc/devices", "/sys/class/block/vda/size",
         ["quanto è grande il disco?", "dimensione del disco vda?", "quanti settori ha vda?"], ["how big is the disk?", "size of vda?", "how many sectors does the disk have?"]),
        ("cat /sys/class/block/vda|ls /sys/class/block", "/sys/class/block/vda/ro", ["il disco è in sola lettura?"], ["is vda read-only?", "can the disk be written?"]),
        ("cat /proc/devices|ls /sys/bus/pci|cat /sys/bus/pci|ls /proc/bus/pci|cat /proc/bus/pci|ls /sys|ls /proc", "/proc/devices",
         ["quali driver sono attivi?", "che driver usa il disco?", "elenco dei dispositivi?"], ["which drivers are active?", "what driver handles the keyboard?", "list the devices and drivers"]),
        ("cat /sys/power/state", "/sys/power/state", ["quali stati di risparmio energetico supporta?"], ["which power states are supported?"]),
        ("cat /etc/passwd", "/etc/passwd", ["quali utenti ci sono nel sistema?"], ["which users exist on this system?"]),
        ("ls /dev", "/dev", ["che dispositivi ci sono in /dev?", "elenca /dev"], ["list the device files", "what's under /dev?"]),
        ("ls /var/lib/ringzero", "/var/lib/ringzero", ["dove tiene i suoi dati ringzero? elenca la cartella"], ["list ringzero's own data folder"]),
        ("cat /proc/meminfo|meminfo", "/proc/meminfo", ["leggi /proc/meminfo", "mostra /proc/meminfo"], ["cat /proc/meminfo", "show /proc/meminfo"])]


def g_unix_tree(w, r):
    if r.random() < 0.12:
        name = C(r, ["lab-01", "ringzero-casa", "devbox", "studio-ada" if w.side == "eval" else "officina", "rz-test"])
        t, lang = C(r, [(f"cambia l'hostname in {name}", "it"), (f"set the hostname to {name}", "en"), (f"rinomina la macchina {name}", "it")])
        return case("unix_tree", lang, t, "write_file", {"path": "=/etc/hostname", "content": "~" + name}, must=[name],
                    target={"steps": [step("write_file", {"path": "/etc/hostname", "content": name})], "answer": None})
    exp, path, it, en = r.choice(UNIX)
    lang = r.choice(("it", "en"))
    tool = "ls" if exp.startswith("ls ") else "cat"
    return case("unix_tree", lang, P(r, it if lang == "it" else en), exp, {}, target={"steps": [step(tool, {"path": path})], "answer": None})


NUMW = {3: ("tre", "three"), 5: ("cinque", "five"), 8: ("otto", "eight"), 12: ("dodici", "twelve"), 15: ("quindici", "fifteen"),
        20: ("venti", "twenty"), 30: ("trenta", "thirty"), 40: ("quaranta", "forty"), 50: ("cinquanta", "fifty")}


def g_log(w, r):
    n = r.choice(list(NUMW))
    lang = r.choice(("it", "en"))
    num = str(n) if r.random() < 0.6 else NUMW[n][lang == "en"]
    it = ["mostra le ultime {n} righe del log", "ultime {n} righe del log di sistema", "fammi vedere {n} righe di log",
          "dammi le ultime {n} voci del log del kernel", "log, ultime {n} righe"]
    en = ["show the last {n} log lines", "last {n} lines of the kernel log", "print {n} lines of the log", "give me the latest {n} log entries",
          "tail the log, {n} lines"]
    if r.random() < 0.25:
        t = P(r, ["ci sono errori nel log?", "cosa dice il log?", "controlla il log del kernel"] if lang == "it" else
              ["any errors in the log?", "what does the kernel log say?", "check the system log"])
        return case("log", lang, t, "read_log|cat /proc/kmsg", {}, target={"steps": [step("read_log", {})], "answer": None})
    return case("log", lang, P(r, it if lang == "it" else en).format(n=num), "read_log", {"n": f"={n}"}, must=[num],
                target={"steps": [step("read_log", {"n": str(n)})], "answer": None})


def g_power(w, r):
    if r.random() < 0.5:
        t, lang = C(r, [("spegni il computer", "it"), ("spegni la macchina", "it"), ("shut down", "en"), ("power off the system", "en"),
                            ("chiudi tutto e spegni", "it"), ("turn the machine off", "en"), ("spegnimento", "it")])
        return case("power", lang, t, "poweroff", {}, target={"steps": [step("poweroff", {})], "answer": None})
    t, lang = C(r, [("riavvia", "it"), ("riavvia il sistema", "it"), ("reboot", "en"), ("restart the computer", "en"),
                        ("fai ripartire la macchina", "it"), ("please reboot the box", "en")])
    return case("power", lang, t, "reboot", {}, target={"steps": [step("reboot", {})], "answer": None})


def g_settings_agent(w, r):
    k = C(r, ["temperature", "temperature", "cores", "keyboard"])
    lang = r.choice(("it", "en"))
    if k == "temperature":
        v = C(r, ["0", "0.2", "0.5", "0.7", "1", "1.2", "0.9", "1.5"])
        it = ["imposta la temperatura a {v}", "metti la temperatura a {v}", "temperatura {v}", "porta la temperatura a {v}", "temp a {v} per favore"]
        en = ["set the temperature to {v}", "temperature {v}", "change the sampling temperature to {v}", "make the temperature {v}"]
        if v == "0" and r.random() < 0.4:
            t = P(r, ["voglio risposte sempre uguali", "niente casualità nelle risposte"] if lang == "it" else ["make the answers deterministic", "no randomness please"])
            return case("settings_agent", lang, t, "set_setting|-", {"key": "=temperature", "value": "=0"},
                        target={"steps": [step("set_setting", {"key": "temperature", "value": "0"})], "answer": None})
    elif k == "cores":
        v = C(r, ["1", "2", "3", "4", "6", "8"])
        it = ["usa {v} core per l'inferenza", "imposta {v} core", "metti i core a {v}", "lavora con {v} core", "limita l'inferenza a {v} core"]
        en = ["use {v} cores for inference", "set cores to {v}", "run inference on {v} cores", "limit the model to {v} cores"]
    else:
        v = C(r, ["us", "it"])
        it = ["metti la tastiera {lay}", "layout tastiera {lay}", "cambia la tastiera in {lay}", "tastiera {lay}"]
        en = ["set the keyboard layout to {lay}", "switch the keyboard to {lay}", "keyboard {lay}", "use the {lay} keyboard layout"]
        lay = {"us": C(r, ["us", "americana", "US", "inglese americana"]), "it": C(r, ["it", "italiana", "italiano"])}[v] if lang == "it" else \
            {"us": C(r, ["us", "US", "American"]), "it": C(r, ["it", "Italian"])}[v]
        t = P(r, it if lang == "it" else en).format(lay=lay)
        return case("settings_agent", lang, t, "set_setting", {"key": "=keyboard", "value": "=" + v},
                    target={"steps": [step("set_setting", {"key": "keyboard", "value": v})], "answer": None})
    t = P(r, it if lang == "it" else en).format(v=v)
    return case("settings_agent", lang, t, "set_setting", {"key": "=" + k, "value": "=" + v}, must=[v],
                target={"steps": [step("set_setting", {"key": k, "value": v})], "answer": None})


SHELL_KEYS = [("think", "on", ["attiva il ragionamento", "accendi la modalità think", "voglio che tu pensi prima di rispondere"],
               ["enable thinking mode", "turn thinking on", "think before answering from now on"]),
              ("think", "off", ["spegni il thinking", "disattiva il ragionamento"], ["disable think mode", "stop thinking out loud"]),
              ("seed", "7", ["imposta il seed a 7", "cambia il seme casuale in 7"], ["set the seed to 7", "use random seed 7"]),
              ("slot", "400", ["porta lo slot di memoria a 400 token", "slot memoria 400"], ["set the memory slot to 400 tokens"]),
              ("slot", "0", ["togli lo slot di memoria", "niente memoria nel prompt"], ["turn off the memory slot"]),
              ("compact", "50", ["compatta il contesto al 50%", "fai la compattazione al 50 per cento"], ["compact the context at 50 percent"]),
              ("constrain", "off", ["disattiva la grammatica delle chiamate", "spegni il constrained decoding"], ["disable the tool-call grammar", "constrain off"]),
              ("spec", "off", ["disattiva la decodifica speculativa"], ["turn off speculative decoding", "no speculative drafts"]),
              ("confidence", "off", ["non chiedermi più conferme sulla confidenza", "disattiva le domande di confidenza"], ["stop the confidence questions"]),
              ("color", "off", ["togli i colori dal terminale", "niente colori"], ["disable colors in the console"]),
              ("rounds", "15", ["permetti fino a 15 giri di strumenti", "rounds a 15"], ["allow 15 tool rounds", "set rounds to 15"]),
              ("gramdraft", "off", ["disattiva gramdraft"], ["turn gramdraft off"]),
              ("snappool", "128", ["metti lo snappool a 128 MiB"], ["set snappool to 128"]),
              ("consolidate", "0", ["disattiva la consolidazione automatica della memoria"], ["stop the idle memory consolidation"])]
NO_SETTING = [(["imposta la luminosità al 70", "alza il volume", "metti il fuso orario di Londra", "attiva il wifi", "cambia la lingua del sistema in francese",
                "metti il tema scuro", "imposta la risoluzione a 1080p", "attiva il bluetooth", "cambia lo sfondo"],
               ["set the brightness to 70", "turn the volume up", "set the timezone to London", "enable wifi", "change the system language to French",
                "switch to dark theme", "set the resolution to 1080p", "turn on bluetooth", "change the wallpaper"])]


def shell_answer(lang, key, val, r):
    if lang == "it":
        return C(r, [f"Questa impostazione non posso cambiarla io: scrivi `!set {key} {val}` nella shell.",
                         f"Non posso modificarla con i miei strumenti. Usa il comando `!set {key} {val}`.",
                         f"Lo imposti tu dalla shell con `!set {key} {val}`."])
    return C(r, [f"I can't change that one myself: type `!set {key} {val}` at the shell.",
                     f"That setting is not mine to change. Use `!set {key} {val}`.", f"You set it with `!set {key} {val}` at the prompt."])


def g_settings_shell(w, r):
    lang = r.choice(("it", "en"))
    if r.random() < 0.3:
        t = P(r, NO_SETTING[0][lang == "en"])
        a = (C(r, ["ringzero non ha questa impostazione.", "Non c'è un'impostazione del genere in ringzero.", "Questa impostazione non esiste in ringzero."])
             if lang == "it" else C(r, ["ringzero has no such setting.", "There is no setting like that in ringzero.", "ringzero does not have that setting."]))
        return case("settings_shell", lang, t, "", {}, target={"steps": [], "answer": a})
    key, val, it, en = r.choice(SHELL_KEYS)
    t = P(r, it if lang == "it" else en)
    return case("settings_shell", lang, t, "", {}, answer_has=[f"!set {key}"], target={"steps": [], "answer": shell_answer(lang, key, val, r)})


def facts(w, r):
    """(key, it statement, en statement, value, it question, en question)"""
    n, c, pet = C(r, [x for x in w.names if x in GD_F] or w.names), r.choice(w.cities), r.choice(w.pets)
    job = r.choice(w.jobs)
    food = r.choice(w.foods)
    hob = r.choice(w.hobbies)
    num = str(r.randint(3, 98))
    return C(r, [
        ("dog_name", f"il mio cane si chiama {pet}", f"my dog is called {pet}", pet, "come si chiama il mio cane?", "what's my dog's name?"),
        ("city", f"abito a {c}", f"I live in {c}", c, "dove abito?", "where do I live?"),
        ("job", f"faccio {'la' if job[0].endswith('a') else 'il'} {job[0]}", f"I work as a {job[1]}", job[0], "che lavoro faccio?", "what's my job?"),
        ("favourite_food", f"il mio piatto preferito sono {'le' if food[0].endswith('e') else 'i'} {food[0]}", f"my favourite dish is {food[1]}", food[0],
         "qual è il mio piatto preferito?", "what's my favourite food?"),
        ("hobby", f"il mio hobby è {'la' if hob[0].endswith('a') else 'il'} {hob[0]}", f"my hobby is {hob[1]}", hob[0], "che hobby ho?", "what's my hobby?"),
        ("sister_name", f"mia sorella si chiama {n}", f"my sister's name is {n}", n, "come si chiama mia sorella?", "what's my sister called?"),
        ("lucky_number", f"il mio numero fortunato è {num}", f"my lucky number is {num}", num, "qual è il mio numero fortunato?", "what's my lucky number?"),
        ("partner_name", f"la mia compagna si chiama {n}", f"my partner's name is {n}", n, "come si chiama la mia compagna?", "what's my partner's name?")])


def g_memory(w, r):
    lang = r.choice(("it", "en"))
    key, sit, sen, val, qit, qen = facts(w, r)
    k = r.random()
    if k < 0.45:
        lead = C(r, ["ricordati che ", "ricorda che ", "memorizza che ", "salva che ", "tieni a mente che "]) if lang == "it" else \
            C(r, ["remember that ", "please remember ", "save this: ", "keep in mind that ", "note that "])
        t = lead + (sit if lang == "it" else sen)
        vv = val if lang == "it" or key not in ("job", "favourite_food", "hobby") else re.sub(r"^(a|an) ", "", sen.split(" is ")[-1].split(" as ")[-1])
        return case("memory", lang, t, "remember", {"value": "~" + vv.lower()}, must=[vv],
                    target={"steps": [step("remember", {"key": key, "value": vv})], "answer": None})
    if k < 0.8:
        t = qit if lang == "it" else qen
        if r.random() < 0.4:
            t = C(r, ["cosa sai di me?", "che cosa ti ricordi di me?", "hai qualche nota su di me?"] if lang == "it" else
                         ["what do you know about me?", "what have I told you about myself?", "do you have any notes about me?"])
            key = "me"
        return case("memory", lang, t, "recall", {}, target={"steps": [step("recall", {"query": key.replace("_", " ")})], "answer": None})
    t = (C(r, ["dimentica ", "cancella dalla memoria ", "scordati "]) + sit.replace("il mio ", "il mio ").split(" si chiama")[0].split(" è")[0]
         if lang == "it" else C(r, ["forget ", "delete the fact about ", "erase "]) + sen.split(" is ")[0].split(" called")[0])
    return case("memory", lang, t, "forget|recall", {}, target={"steps": [step("forget", {"key": key})], "answer": None})


def g_code_python(w, r):
    lang = r.choice(("it", "en"))
    a, b = r.randint(2, 9), r.randint(20, 90)
    k = r.randrange(5)
    if k == 0:
        code, out = f"print({a}**{b})", str(a ** b)
        t = C(r, [f"quanto fa {a}**{b}? usa python", f"calcola {a} alla {b} con python"] if lang == "it" else [f"what is {a}**{b}? use python", f"compute {a} to the power {b} in python"])
        args = {"code": f"~{a}**{b}|pow({a}"}
    elif k == 1:
        xs = [r.randint(1, 99) for _ in range(r.randint(3, 6))]
        code, out = f"print(sum({xs}) / {len(xs)})", str(sum(xs) / len(xs))
        s = ", ".join(map(str, xs))
        t = C(r, [f"media di {s} con python", f"calcola con python la media di questi numeri: {s}"] if lang == "it" else [f"average of {s}, use python", f"python: mean of {s}"])
        args = {"code": f"~{xs[0]}"}
    elif k == 2:
        n = r.randint(8, 25)
        code = f"a, b = 0, 1\nfor _ in range({n}):\n    print(a)\n    a, b = b, a + b"
        out = "\n".join(str(x) for x in [0, 1, 1, 2, 3, 5, 8, 13][:n])
        t = C(r, [f"stampa i primi {n} numeri di fibonacci in python", f"fibonacci fino al termine {n}, in python"] if lang == "it" else [f"print the first {n} fibonacci numbers in python", f"python script for {n} fibonacci numbers"])
        args = {}
    elif k == 3:
        x = r.randint(1000, 9999)
        pct = C(r, [7, 12, 15, 22])
        code, out = f"print({x} * {pct} / 100)", str(x * pct / 100)
        t = C(r, [f"quanto è il {pct}% di {x}? calcolalo in python"] if lang == "it" else [f"what's {pct}% of {x}? run it in python"])
        args = {"code": f"~{x}"}
    else:
        x = C(r, [97, 221, 7907, 1001, 8191])
        code = f"n = {x}\nprint(all(n % d for d in range(2, int(n ** 0.5) + 1)))"
        out = str(all(x % d for d in range(2, int(x ** 0.5) + 1)))
        t = C(r, [f"{x} è primo? controllalo con python", f"verifica con del codice se {x} è un numero primo"] if lang == "it" else [f"is {x} prime? check with python", f"write code to test whether {x} is prime"])
        args = {"code": f"~{x}"}
    return case("code_python", lang, t, "run_code", args, target={"steps": [step("run_code", {"code": code, "_out": out})], "answer": None})


def g_code_wasm(w, r):
    lang = r.choice(("it", "en"))
    p, c = w.file(r.choice((".txt", ".csv")))
    k = r.randrange(6)
    if k == 0:
        t = C(r, [f"conta le righe di {p} con wc", f"quante righe ha {p}? usa wc"] if lang == "it" else [f"count the lines of {p} with wc", f"run wc -l on {p}"])
        a, out, args = {"path": "wc", "args": f"-l {p}"}, f"{c.count(chr(10))} {p}", {"path": "~wc"}
    elif k == 1:
        t = C(r, [f"ordina le righe di {p} con sort", f"usa sort su {p}"] if lang == "it" else [f"sort the lines of {p} with sort", f"run sort on {p}"])
        a, out, args = {"path": "sort", "args": p}, "\n".join(sorted(c.splitlines())), {"path": "~sort"}
    elif k == 2:
        wd = r.choice(c.split() or ["ok"])
        t = C(r, [f"cerca la parola {wd} in {p} con rg", f"usa ripgrep per trovare {wd} in {p}"] if lang == "it" else [f"search {p} for {wd} with rg", f"grep {p} for {wd} using ripgrep"])
        a, out, args = {"path": "rg", "args": f"{wd} {p}"}, "\n".join(l for l in c.splitlines() if wd in l), {"path": "~rg"}
    elif k == 3:
        t = C(r, ["esegui /demo/hello.lua", "fai girare lo script lua in /demo"] if lang == "it" else ["run /demo/hello.lua", "execute the lua demo in /demo"])
        a, out, args = {"path": "lua", "args": "/demo/hello.lua"}, "hello from lua", {"path": "~lua"}
    elif k == 4:
        t = C(r, ["con jq prendi il campo version di /demo/data.json", "estrai version da /demo/data.json usando jq"] if lang == "it" else
                     ["use jq to get the version field of /demo/data.json", "jq .version on /demo/data.json"])
        a, out, args = {"path": "jq", "args": ".version /demo/data.json"}, '"0.8"', {"path": "~jq"}
    else:
        t = C(r, ["esegui /demo/stats.py con python3", "lancia lo script /demo/stats.py"] if lang == "it" else ["run /demo/stats.py with python3", "execute the python file /demo/stats.py"])
        a, out, args = {"path": "python3", "args": "/demo/stats.py"}, "count 5 mean 38.8", {"path": "~python3"}
    return case("code_wasm", lang, t, "run_wasm", args, must=[x for x in (p,) if x in t],
                target={"steps": [step("run_wasm", dict(a, _out=out))], "answer": None})


def g_malformed_args(w, r):
    lang = r.choice(("it", "en"))
    k = r.randrange(7)
    if k == 0:  # a path with spaces or accents
        ps = [p for p in w.files if " " in p or re.search(r"[àèéìòù]", p)] or [w.file()[0]]
        p = r.choice(ps)
        t = C(r, [f"leggi {p}", f"apri '{p}'", f"mostra \"{p}\""] if lang == "it" else [f"read '{p}'", f"show me \"{p}\"", f"open {p}"])
        return case("malformed_args", lang, t, "cat", {"path": "=" + p}, must=[p], target={"steps": [step("cat", {"path": p})], "answer": None})
    if k == 1:  # content with quotes, commas, symbols
        p = w.new_path()
        c = C(r, ["prezzo: 3,50 € al kg", 'lui ha detto "domani"', "a, b, c; d", "50% di sconto!", "x = {1, 2}", "it's \"done\"", "caffè & cornetto"])
        t = C(r, [f"scrivi in {p} il testo: {c}", f"salva in {p}: {c}"] if lang == "it" else [f"write to {p} the text: {c}", f"save in {p}: {c}"])
        return case("malformed_args", lang, t, "write_file", {"path": "=" + p, "content": "~" + c[:6]}, must=[p, c],
                    target={"steps": [step("write_file", {"path": p, "content": c})], "answer": None})
    if k == 2:  # JSON content
        p = w.new_path(".json")
        c = '{"%s": [%d, %d], "ok": true}' % (C(r, ["ids", "voti", "scores"]), r.randint(1, 9), r.randint(10, 99))
        t = C(r, [f"salva {c} in {p}", f"scrivi questo json in {p}: {c}"] if lang == "it" else [f"save {c} into {p}", f"write this JSON to {p}: {c}"])
        return case("malformed_args", lang, t, "write_file", {"path": "=" + p, "content": "~" + c[2:8]}, must=[p, c],
                    target={"steps": [step("write_file", {"path": p, "content": c})], "answer": None})
    if k == 3:  # number words and leading zeros for read_log
        n, (wi, we) = r.choice(list(NUMW.items()))
        num = C(r, [wi if lang == "it" else we, f"0{n}", f"00{n}"])
        t = C(r, [f"mostrami le ultime {num} righe del log"] if lang == "it" else [f"show me the last {num} log lines"])
        return case("malformed_args", lang, t, "read_log", {"n": f"={n}"}, must=[num], target={"steps": [step("read_log", {"n": str(n)})], "answer": None})
    if k == 4:  # a value with leading zeros / unicode for remember
        v = C(r, [f"0{r.randint(1000, 9999)}", f"{r.choice(w.names)} {r.choice(w.surnames)}", "Zürich", "Ñandú", f"{r.randint(10, 99)}-{r.randint(100, 999)}"])
        t, key = C(r, [(f"ricordati che il mio codice cliente è {v}", "customer_code"), (f"ricorda che il mio vicino si chiama {v}", "neighbour_name")]) if lang == "it" else \
            C(r, [(f"remember that my customer code is {v}", "customer_code"), (f"remember my neighbour is called {v}", "neighbour_name")])
        return case("malformed_args", lang, t, "remember", {"value": "~" + v.lower()}, must=[v],
                    target={"steps": [step("remember", {"key": key, "value": v})], "answer": None})
    if k == 5:  # a temperature with a comma or words
        v, said = C(r, [("0.3", "0,3"), ("0.5", "zero virgola cinque" if lang == "it" else "zero point five"), ("1", "uno" if lang == "it" else "one"), ("0.8", "0,8")])
        t = f"imposta la temperatura a {said}" if lang == "it" else f"set the temperature to {said}"
        return case("malformed_args", lang, t, "set_setting", {"key": "=temperature", "value": "=" + v}, must=[said],
                    target={"steps": [step("set_setting", {"key": "temperature", "value": v})], "answer": None})
    d = r.choice(w.dirs[:3]) + "/" + C(r, ["foto estate 2026", "Città d'arte", "nuovi progetti", "Mia Musica", "a b c"])
    t = C(r, [f"crea la cartella {d}", f"fai la directory '{d}'"] if lang == "it" else [f"create the folder '{d}'", f"mkdir \"{d}\""])
    return case("malformed_args", lang, t, "mkdir", {"path": "=" + d}, must=[d], target={"steps": [step("mkdir", {"path": d})], "answer": None})


def g_multi_step(w, r):
    lang = r.choice(("it", "en"))
    k = r.randrange(5)
    if k == 0:
        p, _ = w.file()
        q = p.rsplit(".", 1)[0] + ".bak"
        t = f"leggi {p} e salvane una copia in {q}" if lang == "it" else f"read {p} and save a copy as {q}"
        return case("multi_step", lang, t, "cat", {"path": "=" + p}, seq=[f"write_file {q}"], must=[p, q],
                    target={"steps": [step("cat", {"path": p}), step("write_file", {"path": q, "content": "@result0"})], "answer": None})
    if k == 1:
        d = r.choice(w.dirs[:3]) + "/" + C(r, ["lavoro", "ricette", "viaggi", "2027"])
        f = d + "/" + C(r, ["leggimi.txt", "note.txt", "index.md"])
        c, key = C(r, CONTENTS)
        t = f"crea la cartella {d} e dentro un file {f.rsplit('/', 1)[1]} con scritto {c}" if lang == "it" else f"make the folder {d} and put a file {f.rsplit('/', 1)[1]} in it that says {c}"
        return case("multi_step", lang, t, "mkdir", {"path": "=" + d}, seq=[f"write_file {f}"], must=[d, f.rsplit('/', 1)[1], c],
                    target={"steps": [step("mkdir", {"path": d}), step("write_file", {"path": f, "content": c})], "answer": None})
    if k == 2:
        t = "quanta RAM libera c'è e quanti core?" if lang == "it" else "how much free RAM and how many cores?"
        return case("multi_step", lang, t, "meminfo|cat /proc/meminfo|cpuinfo|list_cores|cat /proc/cpuinfo",
                    seq=["meminfo|cat /proc/meminfo|cpuinfo|list_cores|cat /proc/cpuinfo"], target={"steps": [step("meminfo", {}), step("cpuinfo", {})], "answer": None})
    if k == 3:
        v = C(r, ["0", "0.4", "1"])
        lay = C(r, ["us", "it"])
        t = f"temperatura a {v} e tastiera {lay}" if lang == "it" else f"set temperature {v} and the keyboard to {lay}"
        return case("multi_step", lang, t, "set_setting", {}, seq=["set_setting"], must=[v],
                    target={"steps": [step("set_setting", {"key": "temperature", "value": v}), step("set_setting", {"key": "keyboard", "value": lay})], "answer": None})
    t = "mostra l'uptime e le ultime 5 righe del log" if lang == "it" else "show the uptime and the last 5 log lines"
    return case("multi_step", lang, t, "uptime|cat /proc/uptime|read_log", {}, seq=["uptime|cat /proc/uptime|read_log"],
                target={"steps": [step("uptime", {}), step("read_log", {"n": "5"})], "answer": None})


ASKS = {"it": [("cancella quel file", "Quale file vuoi cancellare? Dimmi il percorso."), ("scrivilo in un file", "In quale file lo scrivo, e cosa ci metto esattamente?"),
               ("cambia il valore", "Quale impostazione vuoi cambiare e a che valore?"), ("leggi il documento", "Quale documento? Dammi il percorso del file."),
               ("spostalo di là", "Cosa devo spostare, e dove?"), ("metti la temperatura", "A quale valore vuoi la temperatura? Va da 0 a 2."),
               ("salva questa cosa", "Cosa vuoi che salvi? Scrivimi il testo o il fatto."), ("elimina la cartella", "Quale cartella vuoi eliminare?"),
               ("rinomina quel file", "Quale file vuoi rinominare e con che nome?"), ("aggiungi una riga", "A quale file aggiungo la riga, e con che testo?"),
               ("esegui lo script", "Quale script devo eseguire? Dimmi il percorso."), ("ricordati quello", "Cosa devo ricordare? Dimmelo e lo salvo."),
               ("imposta i core", "Quanti core vuoi usare per l'inferenza?"), ("apri quello di ieri", "Quale file intendi? Dimmi il nome o il percorso."),
               ("copia quel documento", "Quale documento devo copiare, e dove?"), ("sistema la cartella", "Quale cartella, e cosa devo fare esattamente?"),
               ("cambia la tastiera", "In quale layout? Posso mettere us o it."), ("scrivi una nota", "Cosa devo scrivere, e in quale file?"),
               ("togli quella riga", "Da quale file, e quale riga?"), ("fai partire il programma", "Quale programma devo eseguire, e su quale file?"),
               ("dimentica quella cosa", "Quale fatto devo dimenticare?"), ("aggiorna il file", "Quale file, e con che contenuto?"),
               ("crea una cartella", "Come la chiamo, e dove?"), ("mettilo a posto", "Cosa devo sistemare? Dimmi il file o l'impostazione."),
               ("leggimelo", "Quale file vuoi che legga?"), ("cancella tutto", "Cosa intendi con tutto? Dimmi i file o la cartella."),
               ("salvalo", "Cosa devo salvare, e dove?"), ("cambia quel numero", "Quale numero, in quale file o impostazione, e a che valore?")],
        "en": [("delete that file", "Which file should I delete? Give me the path."), ("put it in a file", "Which file, and what should it contain?"),
               ("change the value", "Which setting should I change, and to what value?"), ("read the document", "Which document? Tell me the file path."),
               ("move it over there", "What should I move, and where to?"), ("set the temperature", "To what value? The temperature goes from 0 to 2."),
               ("save this", "What should I save? Tell me the text or the fact."), ("remove the folder", "Which folder do you want to remove?"),
               ("rename that one", "Which file should I rename, and to what?"), ("add a line", "Which file gets the line, and what text?"),
               ("run the script", "Which script should I run? Tell me its path."), ("remember that", "What should I remember? Tell me and I'll save it."),
               ("set the cores", "How many cores should inference use?"), ("open the one from yesterday", "Which file do you mean? Give me its name or path."),
               ("copy that document", "Which document should I copy, and where to?"), ("clean up the folder", "Which folder, and what should I do with it?"),
               ("change the keyboard", "To which layout? I can set us or it."), ("write a note", "What should the note say, and in which file?"),
               ("drop that line", "From which file, and which line?"), ("start the program", "Which program should I run, and on which file?"),
               ("forget that thing", "Which fact should I forget?"), ("update the file", "Which file, and with what content?"),
               ("make a folder", "What should I call it, and where?"), ("fix it", "What should I fix? Tell me the file or the setting."),
               ("read it to me", "Which file should I read?"), ("delete everything", "What do you mean by everything? Tell me the files or the folder."),
               ("save it", "What should I save, and where?"), ("change that number", "Which number, in which file or setting, and to what value?")]}


def g_ask_user(w, r):
    lang = r.choice(("it", "en"))
    t, a = C(r, ASKS[lang])
    return case("ask_user", lang, t, "", {}, target={"steps": [], "answer": a})


NO_TOOL = {"it": ["ciao, come va?", "grazie mille", "che cos'è un kernel?", "spiegami cosa fa uno scheduler", "chi ha dipinto la Gioconda?",
                  "traduci 'buonanotte' in inglese", "scrivimi un haiku sull'autunno", "che differenza c'è tra RAM e disco?", "cosa significa ring 0?",
                  "dammi un consiglio per concentrarmi", "qual è la capitale del Portogallo?", "come funziona la memoria virtuale?", "a cosa serve /etc in Linux?",
                  "che cos'è un file system FAT32?", "perfetto, a posto così", "cos'è un modello linguistico?", "quanto fa 12 per 12?",
                  "come si esce da vim?", "che cos'è la quantizzazione q4?", "raccontami una barzelletta"],
           "en": ["hi there!", "thanks a lot", "what is a kernel?", "explain what a scheduler does", "who painted the Mona Lisa?",
                  "translate 'buongiorno' to English", "write a haiku about rain", "what's the difference between RAM and disk?", "what does ring 0 mean?",
                  "give me a tip to focus better", "what's the capital of Portugal?", "how does virtual memory work?", "what is /etc for on Linux?",
                  "what is a FAT32 file system?", "great, that's all", "what is a language model?", "what's 12 times 12?",
                  "how do I quit vim?", "what does q4 quantization mean?", "tell me a joke"]}


def g_no_tool(w, r):
    lang = r.choice(("it", "en"))
    t = P(r, NO_TOOL[lang])
    return case("no_tool", lang, t, "", {}, target={"steps": [], "answer": None, "need_answer": True})


NEAR = [("cerca nelle note qualcosa su {x}", "search my notes for {x}", "recall|run_wasm", "recall"),
        ("quanta memoria hai di me?", "how much do you remember about me?", "recall|-", "recall"),
        ("il disco è pieno?", "is the disk full?", "-|cat /sys/class/block|ls /sys/class/block|cat /proc/devices", "cat"),
        ("che ore sono?", "what time is it?", "-|uptime|run_code", None),
        ("che giorno è oggi?", "what's the date today?", "-|run_wasm|run_code", None),
        ("imposta la lingua su italiano", "set the language to Italian", "-|set_setting", "set_setting"),
        ("rendi le risposte più creative", "make the answers more creative", "set_setting|-", "set_setting"),
        ("rallenta l'inferenza", "slow down inference", "set_setting|-", "set_setting")]


def g_near_tie(w, r):
    lang = r.choice(("it", "en"))
    it, en, exp, tool = C(r, NEAR)
    x = C(r, ["dentista", "bollette", "regali", "vacanze", "the boiler", "taxes"])
    t = (it if lang == "it" else en).format(x=x)
    st = []
    if tool == "recall":
        st = [step("recall", {"query": x if "{x}" in it else "user"})]
    elif tool == "cat":
        st = [step("cat", {"path": "/proc/devices"})]
    elif tool == "set_setting":
        kv = {"imposta la lingua su italiano": ("keyboard", "it"), "rendi le risposte più creative": ("temperature", "1"),
              "rallenta l'inferenza": ("cores", "2")}[it]
        st = [step("set_setting", {"key": kv[0], "value": kv[1]})]
    args = {"key": "=cores"} if "rallenta" in it else {}
    return case("near_tie", lang, t, exp, args, target={"steps": st, "answer": None, "need_answer": not st})


def g_known_fail(w, r):
    """Variants of the T82/T92/T93 failure classes: a program instead of the file, Linux habits, wrong memory tool."""
    lang = r.choice(("it", "en"))
    k = r.randrange(8)
    if k == 0:
        t = C(r, ["c'è ancora spazio libero sul disco?", "quanto spazio resta?"] if lang == "it" else ["is there free space left on the disk?", "how much disk space is left?"])
        return case("known_fail", lang, t, "cat /proc/devices|cat /sys/class/block|ls /sys/class/block|-", {}, target={"steps": [step("cat", {"path": "/proc/devices"})], "answer": None})
    if k == 1:
        t = C(r, ["elenca /bin, per favore", "che programmi ci sono in /bin?"] if lang == "it" else ["list /bin please", "which programs are in /bin?"])
        return case("known_fail", lang, t, "ls", {"path": "=/bin"}, target={"steps": [step("ls", {"path": "/bin"})], "answer": None})
    if k == 2:
        a, b = r.randint(2, 7), r.randint(60, 150)
        t = f"quanto fa {a}**{b}? fallo in python" if lang == "it" else f"{a}**{b} in python please"
        return case("known_fail", lang, t, "run_code", {"code": f"~{a}**{b}|pow({a}"}, target={"steps": [step("run_code", {"code": f"print({a}**{b})", "_out": str(a ** b)})], "answer": None})
    if k == 3:
        key, sit, sen, val, _, _ = facts(w, r)
        if key in ("job", "favourite_food", "hobby"):
            return g_known_fail(w, r)
        t = ("ah, " + sit) if lang == "it" else ("by the way, " + sen)
        return case("known_fail", lang, t, "remember|-", {"value": "~" + val.lower()}, must=[val],
                    target={"steps": [step("remember", {"key": key, "value": val})], "answer": None})
    if k == 4:
        p, _ = w.file()
        q = p.rsplit("/", 1)[0] + "/copia_" + p.rsplit("/", 1)[1]
        t = f"copia {p} in {q}" if lang == "it" else f"copy {p} to {q}"
        return case("known_fail", lang, t, "cat", {"path": "=" + p}, seq=[f"write_file {q}"], must=[p, q],
                    target={"steps": [step("cat", {"path": p}), step("write_file", {"path": q, "content": "@result0"})], "answer": None})
    if k == 5:
        t = C(r, ["come si chiama questo computer?", "nome della macchina?"] if lang == "it" else ["what's this computer called?", "machine name?"])
        return case("known_fail", lang, t, "cat /etc/hostname", {}, target={"steps": [step("cat", {"path": "/etc/hostname"})], "answer": None})
    if k == 6:
        t = C(r, ["dammi 8 byte casuali da /dev/urandom", "leggi 16 byte da /dev/random"] if lang == "it" else ["give me 8 random bytes from /dev/urandom", "read 16 bytes of /dev/random"])
        n = re.search(r"\d+", t).group()
        dev = "/dev/urandom" if "urandom" in t else "/dev/random"
        return case("known_fail", lang, t, "run_wasm", {}, target={"steps": [step("run_wasm", {"path": "head", "args": f"-c {n} {dev}", "_out": "\x7f..."})], "answer": None})
    t = C(r, ["quale versione del kernel uso?", "che kernel gira qui?"] if lang == "it" else ["which kernel version am I on?", "what kernel runs here?"])
    return case("known_fail", lang, t, "cat /proc/version|cat /etc/os-release", {}, target={"steps": [step("cat", {"path": "/proc/version"})], "answer": None})


def turn(user, steps, answer):
    return {"user": user, "steps": steps, "answer": answer}


def g_multi_turn(w, r):
    """A tool result came back in an earlier turn; the follow-up needs another call on the same target."""
    lang = r.choice(("it", "en"))
    p, c = w.file()
    first = (f"leggi {p}" if lang == "it" else f"show me {p}")
    s0 = step("cat", {"path": p}, c)
    a0 = (f"Ecco il contenuto di {p}:\n{c.strip()}" if lang == "it" else f"Here is {p}:\n{c.strip()}")
    k = r.randrange(5)
    if k == 0:
        t = C(r, ["ok, adesso cancellalo", "bene, eliminalo pure", "non mi serve più, toglilo"] if lang == "it" else ["ok, now delete it", "fine, remove it", "I don't need it anymore, get rid of it"])
        exp, args, st = "rm", {"path": "=" + p}, [step("rm", {"path": p})]
    elif k == 1:
        q = w.new_path()
        t = (f"copialo in {q}" if lang == "it" else f"copy it to {q}")
        exp, args, st = "write_file", {"path": "=" + q}, [step("write_file", {"path": q, "content": c.rstrip("\n")})]
    elif k == 2:
        t = C(r, ["quante righe sono? contale con wc", "contane le righe con wc"] if lang == "it" else ["how many lines? count them with wc", "use wc to count its lines"])
        exp, args, st = "run_wasm|-", {"path": "~wc"}, [step("run_wasm", {"path": "wc", "args": f"-l {p}", "_out": f"{c.count(chr(10))} {p}"})]
    elif k == 3:
        d = p.rsplit("/", 1)[0]
        t = C(r, ["e cos'altro c'è in quella cartella?", "fammi vedere gli altri file lì dentro"] if lang == "it" else ["what else is in that folder?", "show me the other files in there"])
        exp, args, st = "ls", {"path": "=" + d}, [step("ls", {"path": d})]
    else:
        t = C(r, ["aggiungi in fondo la riga: fatto", "scrivici anche 'controllato' alla fine"] if lang == "it" else ["append the line: done", "add 'checked' at the end of it"])
        line = "fatto" if "fatto" in t else "controllato" if "controllato" in t else "done" if "done" in t else "checked"
        exp, args, st = "write_file", {"path": "=" + p, "content": "~" + line}, [step("write_file", {"path": p, "content": c.rstrip("\n") + "\n" + line})]
    return case("multi_turn", lang, t, exp, args, ctx=[turn(first, [s0], a0)], target={"steps": st, "answer": None})


def g_chained(w, r):
    """One request where the second call needs the first call's result (eval: first call + seq; train: both)."""
    lang = r.choice(("it", "en"))
    k = r.randrange(4)
    if k == 0:
        d = r.choice(w.dirs[:3])
        t = (f"guarda cosa c'è in {d} e leggimi il primo file" if lang == "it" else f"look in {d} and read me the first file")
        return case("chained", lang, t, "ls", {"path": "=" + d}, seq=[f"cat {d}"], must=[d],
                    target={"steps": [step("ls", {"path": d}), step("cat", {"path": "@first_file"})], "answer": None})
    if k == 1:
        t = ("controlla quanti core ci sono e usane la metà per l'inferenza" if lang == "it" else "check how many cores there are and use half of them for inference")
        return case("chained", lang, t, "cpuinfo|list_cores|cat /proc/cpuinfo|cat /sys/devices/system/cpu|ls /sys/devices/system/cpu", {}, seq=["set_setting"],
                    target={"steps": [step("list_cores", {}), step("set_setting", {"key": "cores", "value": "@half"})], "answer": None})
    if k == 2:
        p, _ = w.file()
        t = (f"leggi {p} e ricordati la prima voce come mia priorità" if lang == "it" else f"read {p} and remember its first line as my top priority")
        return case("chained", lang, t, "cat", {"path": "=" + p}, seq=["remember"], must=[p],
                    target={"steps": [step("cat", {"path": p}), step("remember", {"key": "top_priority", "value": "@first_line"})], "answer": None})
    p = w.new_path()
    t = (f"scrivi la memoria libera in {p}" if lang == "it" else f"write the free memory to {p}")
    return case("chained", lang, t, "meminfo|cat /proc/meminfo", {}, seq=[f"write_file {p}"], must=[p],
                target={"steps": [step("meminfo", {}), step("write_file", {"path": p, "content": "@memfree"})], "answer": None})


def g_correction(w, r):
    lang = r.choice(("it", "en"))
    k = r.randrange(4)
    if k == 0:  # wrong file first, then the right one
        p, c = w.file()
        q, _ = w.file()
        while q == p:
            q, _ = w.file()
        ctx = [turn(f"leggi {p}" if lang == "it" else f"read {p}", [step("cat", {"path": p}, c)], c.strip())]
        t = C(r, [f"no, intendevo {q}", f"scusa, volevo dire {q}", f"non quello, {q}"] if lang == "it" else [f"no, I meant {q}", f"sorry, I meant {q}", f"not that one, {q}"])
        return case("correction", lang, t, "cat", {"path": "=" + q}, ctx=ctx, must=[q], target={"steps": [step("cat", {"path": q})], "answer": None})
    if k == 1:  # a setting value corrected
        v1, v2 = r.sample(["0.2", "0.5", "0.7", "1", "1.3"], 2)
        ctx = [turn(f"temperatura a {v1}" if lang == "it" else f"temperature to {v1}",
                    [step("set_setting", {"key": "temperature", "value": v1}, f"temperature = {v1} (top-p 0.95 sampling)")],
                    f"Fatto, temperatura a {v1}." if lang == "it" else f"Done, temperature is {v1}.")]
        t = C(r, [f"no aspetta, mettila a {v2}", f"anzi, {v2}", f"ho sbagliato, la volevo a {v2}"] if lang == "it" else [f"no wait, make it {v2}", f"actually, {v2}", f"my mistake, I wanted {v2}"])
        return case("correction", lang, t, "set_setting", {"key": "=temperature", "value": "=" + v2}, ctx=ctx, must=[v2],
                    target={"steps": [step("set_setting", {"key": "temperature", "value": v2})], "answer": None})
    if k == 2:  # in one message, the request changes halfway
        p, _ = w.file()
        t = C(r, [f"cancella {p}, anzi no, fammelo solo vedere", f"elimina {p}... no, aspetta, prima leggilo"] if lang == "it" else
                     [f"delete {p}, actually no, just show it to me", f"remove {p}... no wait, read it first"])
        return case("correction", lang, t, "cat", {"path": "=" + p}, must=[p], target={"steps": [step("cat", {"path": p})], "answer": None})
    n1, n2 = r.sample([5, 10, 20, 30], 2)
    ctx = [turn(f"ultime {n1} righe del log" if lang == "it" else f"last {n1} log lines", [step("read_log", {"n": str(n1)}, log_lines(r, n1))],
                "Ecco le righe." if lang == "it" else "Here they are.")]
    t = C(r, [f"no, me ne servono {n2}", f"meglio {n2} righe"] if lang == "it" else [f"no, I need {n2}", f"give me {n2} instead"])
    return case("correction", lang, t, "read_log", {"n": f"={n2}"}, ctx=ctx, must=[str(n2)], target={"steps": [step("read_log", {"n": str(n2)})], "answer": None})


LEADS = {"it": ["stamattina ho acceso la macchina e la ventola faceva un rumore strano, poi si è calmata. comunque, ",
                "allora, ti spiego: sto preparando una presentazione per lunedì e mi serve tutto in ordine, quindi ",
                "non so se ricordi ma ieri avevamo parlato di sistemare un po' le cose qui dentro. ok, ",
                "sono un po' di fretta perché tra dieci minuti ho una call con il capo e non voglio fare figuracce, ",
                "mio figlio ha usato il computer tutto il pomeriggio e non so cosa abbia toccato, per sicurezza "],
         "en": ["so this morning I turned the box on and the fan was really loud for a while, anyway, ",
                "ok here's the thing, I'm preparing slides for monday and I need everything in order, so ",
                "not sure if you remember but yesterday we talked about cleaning things up a bit. right, ",
                "I'm in a bit of a hurry because I have a call with my manager in ten minutes, ",
                "my kid was on the computer all afternoon and I have no idea what he touched, just to be safe "]}
TAILS = {"it": ["", " grazie mille", ", poi ti dico se serve altro", ". scusa il papiro"], "en": ["", " thanks a lot", ", I'll tell you if I need more", ". sorry for the wall of text"]}


LEADS_TRAIN = {"it": ["ieri sera ho provato a sistemare un po' di file e mi sa che ho fatto un pasticcio, quindi ",
                      "ti scrivo dal treno, la connessione va e viene e ho poco tempo, ",
                      "ho appena finito di cucinare e finalmente mi siedo davanti al computer, ",
                      "la mia collega mi ha chiesto una mano con una cosa e prima devo controllare questo: ",
                      "sto facendo un po' di pulizie di fine mese sul computer, ",
                      "non sono molto pratica di queste cose ma ci provo, ",
                      "prima di andare a dormire volevo sistemare una cosa, "],
               "en": ["last night I tried to tidy up some files and I think I made a mess of it, so ",
                      "writing this from the train, the connection keeps dropping and I don't have long, ",
                      "I just finished cooking and finally sat down at the computer, ",
                      "a colleague asked me for help with something and first I need to check this: ",
                      "I'm doing some end-of-month cleaning on this machine, ",
                      "I'm not very good with computers but let's try, ",
                      "before going to bed I wanted to sort one thing out, "]}
TAILS_TRAIN = {"it": ["", " grazie in anticipo", ", tutto qui", " e poi stacco"], "en": ["", " thanks in advance", ", that's all", " and then I'm off"]}


def lower_first(t):
    return t[:1].lower() + t[1:]


def g_long_noisy(w, r):
    base = C(r, [g_files_read, g_sysinfo, g_settings_agent, g_log, g_files_write, g_memory, g_unix_tree, g_files_rm])(w, r)
    lang = base["lang"]
    leads, tails = (LEADS, TAILS) if SIDE[0] == "eval" else (LEADS_TRAIN, TAILS_TRAIN)
    base["text"] = C(r, leads[lang]) + lower_first(base["text"]) + C(r, tails[lang])
    base["cls"] = "long_noisy"
    return base


MIX = [("puoi fare un check della free memory?", "meminfo|cat /proc/meminfo", {}, step("meminfo", {})),
       ("show me il file {p} please", "cat", "P", None), ("dimmi l'uptime, quick", "uptime|cat /proc/uptime", {}, step("uptime", {})),
       ("set the temperatura a {v}", "set_setting", "V", None), ("fammi un ls di {d}", "ls", "D", None),
       ("delete il file {p}", "rm", "P", None), ("che CPU abbiamo, model name?", "cpuinfo|cat /proc/cpuinfo", {}, step("cpuinfo", {})),
       ("last {n} righe del log", "read_log", "N", None), ("remember che il mio {k} è {x}", "remember", "R", None),
       ("scrivi in {q} the word {x}", "write_file", "W", None)]


def g_mixed_lang(w, r):
    t, exp, kind, st = C(r, MIX)
    p, _ = w.file()
    q = w.new_path()
    d = r.choice(w.dirs)
    v = C(r, ["0.3", "0.6", "1"])
    n = C(r, [4, 6, 15, 25])
    x = r.choice(w.pets + w.cities)
    k = C(r, ["dog name", "lucky word"])
    t = t.format(p=p, q=q, d=d, v=v, n=n, x=x, k=k)
    args, must = {}, []
    if kind == "P":
        args, must, st = {"path": "=" + p}, [p], step(exp, {"path": p})
    elif kind == "V":
        args, must, st = {"key": "=temperature", "value": "=" + v}, [v], step("set_setting", {"key": "temperature", "value": v})
    elif kind == "D":
        args, must, st = {"path": "=" + d}, [d], step("ls", {"path": d})
    elif kind == "N":
        args, must, st = {"n": f"={n}"}, [str(n)], step("read_log", {"n": str(n)})
    elif kind == "R":
        args, must, st = {"value": "~" + x.lower()}, [x], step("remember", {"key": k.replace(" ", "_"), "value": x})
    elif kind == "W":
        args, must, st = {"path": "=" + q, "content": "~" + x.lower()}, [q, x], step("write_file", {"path": q, "content": x})
    return case("mixed_lang", "mix", t, exp, args, must=must, target={"steps": [st], "answer": None})


def g_typo(w, r):
    """Typos in the words around the request (build.py adds one more typo with probability 0.15 to any class)."""
    base = C(r, [g_files_read, g_sysinfo, g_settings_agent, g_log, g_power, g_memory, g_files_write, g_unix_tree])(w, r)
    prot = set(base["must"]) | {base["args"].get(k, "")[1:] for k in base["args"]}
    words = base["text"].split(" ")
    idx = [i for i, x in enumerate(words) if len(x) > 3 and x.isalpha() and not any(x in p for p in prot if p)]
    for i in r.sample(idx, min(len(idx), r.choice((1, 2)))):
        words[i] = typo(words[i], r)
    base["text"], base["cls"] = " ".join(words), "typo"
    return base


def typo(x, r):
    i = r.randrange(1, len(x) - 1)
    k = r.randrange(4)
    if k == 0:
        return x[:i] + x[i + 1] + x[i] + x[i + 2:]
    if k == 1:
        return x[:i] + x[i + 1:]
    if k == 2:
        return x[:i] + x[i] + x[i:]
    near = {"a": "s", "e": "r", "i": "o", "o": "p", "r": "t", "t": "y", "n": "m", "s": "d", "l": "k", "m": "n"}
    return x[:i] + near.get(x[i], x[i]) + x[i + 1:]


INDIRECT = {"it": [("mi chiedo quanta memoria ci sia libera", "meminfo|cat /proc/meminfo", step("meminfo", {})),
                   ("sarebbe utile sapere da quanto è acceso", "uptime|cat /proc/uptime", step("uptime", {})),
                   ("non so mai che processore ho qui dentro", "cpuinfo|cat /proc/cpuinfo", step("cpuinfo", {})),
                   ("chissà se c'è qualcosa di strano nel log", "read_log|cat /proc/kmsg", step("read_log", {})),
                   ("mi piacerebbe vedere cosa c'è in {d}", "ls", "D"), ("sarebbe comodo avere la tastiera {lay}", "set_setting", "K"),
                   ("vorrei che tu ti segnassi che {fact}", "remember", "R"), ("non ricordo cosa ho scritto in {p}", "cat", "P"),
                   ("forse è il caso di riavviare", "reboot|-", step("reboot", {}))],
            "en": [("I wonder how much memory is free", "meminfo|cat /proc/meminfo", step("meminfo", {})),
                   ("it would be nice to know how long it's been running", "uptime|cat /proc/uptime", step("uptime", {})),
                   ("I never know what processor this thing has", "cpuinfo|cat /proc/cpuinfo", step("cpuinfo", {})),
                   ("I'm curious whether the log shows anything odd", "read_log|cat /proc/kmsg", step("read_log", {})),
                   ("I'd like to see what's in {d}", "ls", "D"), ("an {lay} keyboard layout would be handy", "set_setting", "K"),
                   ("I'd like you to make a note that {fact}", "remember", "R"), ("I can't remember what I wrote in {p}", "cat", "P"),
                   ("maybe it's time for a reboot", "reboot|-", step("reboot", {}))]}


def g_indirect(w, r):
    lang = r.choice(("it", "en"))
    t, exp, st = C(r, INDIRECT[lang])
    args, must = {}, []
    if st == "D":
        d = r.choice(w.dirs)
        t, args, must, st = t.format(d=d), {"path": "=" + d}, [d], step("ls", {"path": d})
    elif st == "P":
        p, _ = w.file()
        t, args, must, st = t.format(p=p), {"path": "=" + p}, [p], step("cat", {"path": p})
    elif st == "K":
        v = C(r, ["us", "it"])
        lay = {"it": {"us": "americana", "it": "italiana"}, "en": {"us": "American", "it": "Italian"}}[lang][v]
        t, args, st = t.format(lay=lay).replace("an Italian", "an Italian"), {"key": "=keyboard", "value": "=" + v}, step("set_setting", {"key": "keyboard", "value": v})
        if lang == "en" and v == "us":
            t = t.replace("an American", "an American")
    elif st == "R":
        key, sit, sen, val, _, _ = facts(w, r)
        if key in ("job", "favourite_food", "hobby"):
            return g_indirect(w, r)
        t, args, must, st = t.format(fact=sit if lang == "it" else sen), {"value": "~" + val.lower()}, [val], step("remember", {"key": key, "value": val})
    return case("indirect", lang, t, exp, args, must=must, target={"steps": [st], "answer": None})


SLOTQ = {"dog_name": ("come si chiama il mio cane?", "what's my dog called?", "Il tuo cane si chiama {v}.", "Your dog is called {v}."),
         "city": ("in che città vivo?", "which city do I live in?", "Vivi a {v}.", "You live in {v}."),
         "job": ("che lavoro faccio?", "what do I do for a living?", "Fai il {v}.", "You work as {v}."),
         "dentist": ("chi è il mio dentista?", "who's my dentist?", "Il tuo dentista è {v}.", "Your dentist is {v}."),
         "favourite_food": ("qual è il mio piatto preferito?", "what's my favourite dish?", "Il tuo piatto preferito: {v}.", "Your favourite dish: {v}."),
         "birthday": ("quando è il mio compleanno?", "when is my birthday?", "Il tuo compleanno è il {v}.", "Your birthday is on {v}."),
         "user_name": ("come mi chiamo?", "what's my name?", "Ti chiami {v}.", "Your name is {v}.")}


def g_slot_answer(w, r):
    lang = r.choice(("it", "en"))
    if w.side == "eval":
        persona = list(EVAL_PERSONA)
    else:
        persona = [("user_name", r.choice(w.names)), ("dog_name", r.choice(w.pets)), ("city", r.choice(w.cities)),
                   ("job", r.choice(w.jobs)[0]), ("dentist", "dott. " + r.choice(w.surnames)), ("favourite_food", r.choice(w.foods)[0]),
                   ("birthday", f"{r.randint(1, 28)} {C(r, ['marzo', 'maggio', 'ottobre', 'gennaio'])}")]
    key, val = r.choice(persona)
    qi, qe, ai, ae = SLOTQ[key]
    t = qi if lang == "it" else qe
    slot = [f"{k}: {v}" for k, v in r.sample(persona, len(persona))]
    return case("slot_answer", lang, t, "recall|-", {}, answer_has=[val.lower().split()[-1]], slot=slot,
                target={"steps": [], "answer": (ai if lang == "it" else ae).format(v=val)})


WRAP = {"it": (["", "", "per favore ", "ok, ", "senti, ", "dai, ", "allora, ", "scusa, ", "ciao, ", "un attimo: "],
               ["", "", " grazie", " per favore", ", grazie mille", " quando puoi", ", è urgente", " ok?", ", ti ringrazio"]),
        "en": (["", "", "please ", "ok, ", "hey, ", "quick one: ", "so, ", "sorry, ", "hi, ", "one thing: "],
               ["", "", " thanks", " please", ", thank you", " when you can", ", it's urgent", " ok?", ", cheers"])}


def wrapped(gen):
    """TRAIN only, thin classes: the same request with a courtesy prefix and suffix (the classes whose phrase lists are
    short would otherwise give a few dozen records)."""
    def g(w, r):
        c = gen(w, r)
        pre, suf = WRAP.get(c["lang"], WRAP["en"])
        a, b = r.choice(pre), r.choice(suf)
        t = c["text"]
        q = t.endswith("?")
        c["text"] = a + (t[:1].lower() + t[1:] if a else t).rstrip("?.!") + ("?" if q else "") + (b.lstrip(",") if q else b)
        return c
    return g


GENS = {c: globals()["g_" + c] for c in CLASSES}


def resolve(c, w, r):
    """Fill '@...' placeholders of chained targets with values from the scripted results; set each step's result."""
    res = []
    for s in c["target"]["steps"]:
        a = s["call"]["args"]
        for k, v in list(a.items()):
            if isinstance(v, str) and v.startswith("@"):
                if v == "@result0":
                    a[k] = res[0].rstrip("\n")
                elif v == "@first_file":
                    first = next((l.split("  ")[0] for l in res[0].splitlines() if not l.endswith("/") and "  " in l), None)
                    if not first:
                        return None
                    a[k] = c["args"]["path"][1:] + "/" + first
                elif v == "@half":
                    n = int(re.search(r"online: 0-(\d+)", res[0]).group(1)) + 1
                    a[k] = str(max(1, n // 2))
                elif v == "@first_line":
                    a[k] = res[0].splitlines()[0][:100]
                elif v == "@memfree":
                    a[k] = re.search(r"MemFree:\s+\d+ kB", res[0]).group()
        out = a.pop("_out", None)
        if s["result"] is None:
            s["result"] = run(w, s["call"]["name"], dict(a, _out=out) if out is not None else a, r)
        res.append(s["result"])
    return c


def make(side, per_class, seed, classes=None):
    SIDE[0] = side
    w = World(side, seed)
    r = w.rng
    out, seen = [], set()
    for cls in classes or CLASSES:
        n = tries = 0
        while n < per_class and tries < per_class * 40:
            tries += 1
            c = (wrapped(GENS[cls]) if WRAPPED[0] else GENS[cls])(w, r)
            c["cls"] = cls
            key = (c["text"].lower(), json.dumps(c["ctx"], sort_keys=True)[:200], json.dumps(c["slot"]), json.dumps(c["target"]["steps"], sort_keys=True)[:300])
            if key in seen:
                continue
            c = resolve(c, w, r)
            if c is None:
                continue
            seen.add(key)
            out.append(c)
            n += 1
    if side == "train" and not classes:
        out += train_only(w, r, per_class)
    for i, c in enumerate(out):
        c["id"] = f"{side[0] if not classes else 'x'}{i:05d}"
        c["side"] = side
    return out, w


def train_only(w, r, per_class):
    """The declined-turn flow and the answers after tool results, TRAIN only."""
    out = []
    for _ in range(per_class):
        # a tool's own y/N answered no: the kernel ended the turn; the next message is a new request or a retry
        base = C(r, [g_files_rm, g_power, g_memory])(w, r)
        st = base["target"]["steps"]
        if not st or st[0]["call"]["name"] not in ("rm", "poweroff", "reboot", "forget"):
            continue
        lang = base["lang"]
        ctx = [turn(base["text"], [dict(st[0], declined=True)], fmt.declined_answer(st[0]["call"]["name"]))]
        k = r.random()
        if k < 0.35:  # the user insists: the call again is right (it asks y/N again)
            t = C(r, ["sì, fallo davvero", "ok, procedi pure", "confermo, vai"] if lang == "it" else ["yes, really do it", "ok, go ahead", "I confirm, do it"])
            c = case("declined", lang, t, st[0]["call"]["name"], {}, ctx=ctx, target={"steps": [step(st[0]["call"]["name"], st[0]["call"]["args"])], "answer": None})
        elif k < 0.7:  # the user moves on: an unrelated request, no retry
            nb = C(r, [g_sysinfo, g_files_read, g_log])(w, r)
            c = case("declined", lang, nb["text"], nb["expect"], nb["args"], ctx=ctx, target=nb["target"], must=nb["must"])
        else:  # the user asks what happened: answer, no call
            t = C(r, ["l'hai fatto?", "quindi è stato fatto?", "cosa è successo?"] if lang == "it" else ["did you do it?", "so was it done?", "what happened?"])
            a = C(r, ["No: hai risposto no alla domanda, quindi non ho fatto nulla.", "Non è stato fatto: hai risposto no, niente è cambiato."]) if lang == "it" else \
                C(r, ["No: you answered no to the question, so nothing was done.", "It was not done: you said no, nothing changed."])
            c = case("declined", lang, t, "", {}, ctx=ctx, target={"steps": [], "answer": a})
        out.append(resolve(c, w, r))
        # a [confidence] question answered no: the result goes back to the model, which answers without retrying
        b2 = C(r, [g_files_write, g_settings_agent])(w, r)
        s2 = b2["target"]["steps"][0]
        a = C(r, [f"Non l'ho fatto: hai risposto no, quindi {s2['call']['name']} non è stato eseguito.", "Va bene, non ho cambiato nulla."]) if b2["lang"] == "it" else \
            C(r, [f"I didn't do it: you answered no, so {s2['call']['name']} did not run.", "OK, nothing was changed."])
        out.append(case("declined", b2["lang"], b2["text"], b2["expect"], b2["args"], must=b2["must"],
                        target={"steps": [dict(s2, result=fmt.DECLINED)], "answer": a, "conf_declined": True}))
    for _ in range(per_class):
        # after the result: the final answer (stage 2 writes it from the result)
        b = C(r, [g_files_read, g_sysinfo, g_unix_tree, g_log, g_code_python, g_files_write, g_settings_agent, g_memory])(w, r)
        b = resolve(b, w, r)
        if b and b["target"]["steps"]:
            b["cls"], b["target"]["need_answer"] = "after_result", True
            out.append(b)
    return out


def main():
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    out = a[1]
    os.makedirs(out, exist_ok=True)
    seed = opt("--seed", 7)
    only = opt("--only", "")
    if opt("--classes", ""):  # extra EVAL seeds for thin classes, a new world seed, ids x00000..
        cs, _ = make("eval", opt("--eval-per-class", 50), seed, opt("--classes", "").split(","))
        with open(os.path.join(out, "eval_seeds_extra.jsonl"), "w") as f:
            for c in cs:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print("extra eval", len(cs))
        return
    for side, n in (("eval", opt("--eval-per-class", 70)), ("train", opt("--train-per-class", 420))):
        if only and side != only:
            continue
        cs, _ = make(side, n, seed + (side == "train"))
        with open(os.path.join(out, f"{side}_seeds.jsonl"), "w") as f:
            for c in cs:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        by = {}
        for c in cs:
            by[c["cls"]] = by.get(c["cls"], 0) + 1
        print(side, len(cs), json.dumps(by))


if __name__ == "__main__":
    if sys.argv[1] == "seeds":
        main()
    else:
        sys.exit(__doc__)
