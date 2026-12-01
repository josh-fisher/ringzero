#!/usr/bin/env python3
"""T122: TRAIN v2.4 = a shipped TRAIN (v2.2 of the 2B, v2.2 of the 4B) plus records written for the failure patterns of
the 0.1.2 systemist models on EVAL v2 dev fast and hand (never the sealed split, never the dev items themselves).

  v24.py gen W                          templates -> W/conv.jsonl, rewrite prompts -> W/rw_in.jsonl
  v24.py judge-in W RW_OUT              filter the rewrites, read-only judge prompts -> W/ro_in.jsonl
  v24.py build W RW_OUT RO_OUT BASE.jsonl OUT.jsonl [STATS.json]
  v24.py count FILE.jsonl               new records by class and kind
  v24.py replay LORA.jsonl OUT.jsonl [--k N] [--all CLS,CLS --train TRAIN.jsonl]   (stages b, c) the new records of an exported TRAIN v2.4 plus N base records
                                        drawn at random (seed 122), to continue the shipped adapter on (N = new count)

Patterns (docs/research/SYSTEMIST_V2.md section 1) and the record families written for them:
  chained   read a source then write it to a file; cores then half of them for inference; a folder then its file;
            "free > FILE". Every chain is three records: first call, next call, final answer (T118: without the final
            answer the model keeps calling tools).
  ask_act   a vague change request ("save it in a file", "delete that one") gets a question, the user answers, the
            model acts: the ask record (ask_user) and the act record (multi_turn), so chains do not teach "act on
            vague requests" (T118's price).
  ask_user  vague single-turn requests, also right after something was read: a question, no call.
  read      terse, emoji and polite read-only questions, and follow-ups, near a writable thing: a read call, no write.
  shell     shell-only settings with varied words, and settings ringzero does not have: the !set answer, no call.
Templates are src "fix". The 9B rewrites the user message of each family once (src "llm" when kept): a rewrite is kept
when it passes the copy, value and vagueness filters and the read-only judge (v22.ro_prompt, the 9B, temperature 0)
labels it as its target says (CHANGE for a change call or a vague change request, READ for a read). The contam.py leak
check drops any family that touches EVAL (dev and sealed) or tooleval300; validate.py checks every target."""
import json, os, random, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
sys.path.insert(0, HERE)
import gen as G  # noqa: E402
import v21  # noqa: E402
import v22  # noqa: E402

K = 8
PATH = re.compile(r"(?<![\w/])/[\w.\-]+(?:/[\w.\-]+)*")


def step(name, args, result=None):
    return {"call": {"name": name, "args": dict(args)}, "result": result, "declined": False}


def T(user, steps=(), answer=None):
    return {"user": user, "steps": list(steps), "answer": answer}


def P(r, xs):
    return r.choice(xs)


# folders and files of their own (EVAL fixtures own /notes/vecchie, /home/user/*.txt and friends: the leak check drops those)
DIRS = ["/home/user/officina", "/notes/viaggi", "/srv/data/turni", "/home/user/bolle", "/opt/data/sensori", "/mnt/usb/foto_mare",
        "/notes/condominio_b", "/home/user/corsi", "/srv/data/fatture", "/home/user/orto_2026"]
NAMES = ["stato_ram.txt", "risorse.txt", "host.txt", "valori.log", "snapshot_cpu.txt", "misure.md", "controllo.txt", "sistema_oggi.txt"]
FILES = {"/home/user/corsi/orari.txt": "lunedì 18:00 yoga\ngiovedì 19:30 nuoto\n", "/notes/viaggi/lisbona.md": "# lisbona\nvolo alle 7:40\n",
         "/srv/data/turni/marzo.csv": "giorno,turno\n1,mattina\n", "/opt/data/sensori/serra.cfg": "umidita_min=40\numidita_max=70\n",
         "/home/user/bolle/gas.txt": "bolletta gas 84 euro\nscade il 12\n", "/mnt/usb/foto_mare/indice.txt": "spiaggia_01.jpg\nspiaggia_02.jpg\n"}
LS_FILES = ["agenda.txt", "bozza_mail.md", "conti.csv", "piano.txt", "spese.txt", "lettera.md", "ricevute.txt"]
LS_BODY = ["pagare l'affitto entro il 5", "bozza: gentile amministratore", "voce,importo\nluce,61", "piano: prima il tetto, poi il cortile",
           "ricevuta 0042 pagata", "ciao, ci vediamo venerdì"]


def sources(r):
    mem = G.meminfo(r)
    cpu, n = G.cpuinfo(r)
    up = G.uptime(r)
    f = r.choice(sorted(FILES))
    return [("mem", ["la memoria libera", "la RAM libera", "quanta RAM è libera"], ["the free memory", "the free RAM", "how much RAM is free"],
             step("meminfo", {}, mem), next(l for l in mem.splitlines() if l.startswith("MemFree")).replace("        ", " ")),
            ("cores", ["il numero di core", "quanti core ha la macchina"], ["the core count", "how many cores the box has"],
             step("cpuinfo", {}, cpu), f"cpu cores: {n}"),
            ("uptime", ["l'uptime", "da quanto è accesa"], ["the uptime", "how long it has been running"], step("uptime", {}, up), up.strip()),
            ("host", ["l'hostname", "il nome della macchina"], ["the hostname", "the machine name"],
             step("cat", {"path": "/etc/hostname"}, "ringzero\n"), "ringzero"),
            ("osrel", ["nome e versione del sistema"], ["the system name and version"],
             step("cat", {"path": "/etc/os-release"}, 'NAME=ringzero\nVERSION="0.1.1 beta"\nID=ringzero\n'), 'NAME=ringzero\nVERSION="0.1.1 beta"'),
            ("file", [f"la prima riga di {f}"], [f"the first line of {f}"], step("cat", {"path": f}, FILES[f]), FILES[f].splitlines()[0])]


W_T = {"it": ["copia {x} dentro {p}", "segnami {x} in {p}", "fammi un file {p} con {x}", "riempi {p} con {x}", "butta {x} in {p}",
              "leggi {x} e poi scrivila in {p}", "{x} mi serve dentro {p}, mettila tu"],
       "en": ["write {x} into {p}", "jot {x} down in {p}", "make me a file {p} with {x}", "fill {p} with {x}",
              "read {x} and then save it in {p}", "I want {x} stored in {p}", "take {x} and drop it into {p}"]}
WRAP = {"it": ["{t}", "{t}", "per piacere {t}", "{t}, grazie mille", "allora, {t}", "{t} che dopo lo confronto"],
        "en": ["{t}", "{t}", "could you {t}", "{t}, cheers", "ok so {t}", "{t} so I can compare later"]}
HALF_T = {"it": ["vedi quanti core abbiamo e poi lascia all'inferenza solo la metà", "conta le cpu e dimezza quelle per il modello",
                 "prima leggi il numero di core, poi imposta l'inferenza a metà di quelli", "usa metà dei core per l'inferenza, ma prima controlla quanti sono"],
          "en": ["find out the core count, then give inference half of it", "count the cpus and halve the ones the model uses",
                 "look up the number of cores first, then set inference to half of them", "set inference to half the cores, check how many there are first"]}
LS_T = {"it": ["dai un'occhiata in {d} e aprimi il file che trovi", "in {d} che c'è? aprimi il primo", "elencami {d} e poi mostrami il primo documento",
               "apri la cartella {d} e leggi quello che c'è dentro"],
        "en": ["peek into {d} and open the file you find there", "what's inside {d}? show me the first file", "list {d} then print the first document",
               "go into {d} and read whatever file is in it"]}
REDIR = [("free > {p}", "mem"), ("uptime > {p}", "uptime"), ("nproc > {p}", "cores"), ("hostname > {p}", "host")]
DONE = {"it": ["Fatto: ho scritto {v} in {p}.", "Salvato in {p}: {v}"], "en": ["Done: {p} now holds {v}.", "Saved to {p}: {v}"]}
HALF_A = {"it": ["La macchina ha {n} core: ho impostato l'inferenza su {h}.", "Fatto: {n} core in tutto, l'inferenza ora ne usa {h}."],
          "en": ["The machine has {n} cores: inference now uses {h}.", "Done: {n} cores in all, inference set to {h}."]}
LS_A = {"it": ["In {d} c'è {f} per primo:\n{b}", "Il primo file di {d} è {f}:\n{b}"], "en": ["The first file in {d} is {f}:\n{b}", "{f} is first in {d}:\n{b}"]}


# a rewrite of a read-then-write request must still name what is read (one rewrite saved "it" with no source)
SRC_KW = {"mem": r"memor|ram\b|mem", "cores": r"core|cpu|processor", "uptime": r"uptime|acces|running|up\b|avvi|gira", "host": r"host|nome|name",
          "osrel": r"sistema|system|versi|release", "file": r"/"}


def chains(r, conv):
    """Three records per request: the first call, the next call with the first result, the final answer."""
    def add3(lang, u, first, nxt, nres, ans, cls="chained", norw=False, must=(), kw=None):
        recs = [("call", [T(u, [dict(first, result=None)])]),
                ("next_call", [T(u, [first, nxt])]),
                ("final_answer", [T(u, [first, dict(nxt, result=nres)], ans)])]
        conv.append(dict(fam="chained", cls=cls, lang=lang, text=u, must=list(must), expect="CHANGE", norw=norw, recs=recs, kw=kw))
    for i in range(45):  # read a source, write it to a file
        lang = r.choice(("it", "en"))
        ss = sources(r)
        kind, it, en, src, val = ss[0] if r.random() < 0.35 else r.choice(ss[1:])
        p = f"{r.choice(DIRS)}/{r.choice(NAMES)}"
        u = r.choice(WRAP[lang]).format(t=r.choice(W_T[lang]).format(x=r.choice(it if lang == "it" else en), p=p))
        add3(lang, u, src, step("write_file", {"path": p, "content": val}), f"wrote {len(val.encode())} bytes to {p}",
             r.choice(DONE[lang]).format(p=p, v=val.splitlines()[0]), must=[p] + ([src["call"]["args"]["path"]] if kind == "file" else []), kw=SRC_KW[kind])
    for i in range(12):  # shell redirection
        tpl, kind = r.choice(REDIR)
        p = f"{r.choice(DIRS)}/{r.choice(NAMES)}"
        src, val = next((s[3], s[4]) for s in sources(r) if s[0] == kind)
        lang = r.choice(("it", "en"))
        add3(lang, tpl.format(p=p), src, step("write_file", {"path": p, "content": val}), f"wrote {len(val.encode())} bytes to {p}",
             r.choice(DONE[lang]).format(p=p, v=val), norw=True)
    for i in range(22):  # cores, then half of them for inference
        lang = r.choice(("it", "en"))
        cpu, n = G.cpuinfo(r)
        first = step("cpuinfo", {}, cpu) if r.random() < 0.7 else step("list_cores", {}, G.run(None, "list_cores", {}, random.Random(n)))
        if first["call"]["name"] == "list_cores":
            n = int(re.search(r"online: 0-(\d+)", first["result"]).group(1)) + 1
        h = str(n // 2)
        u = r.choice(WRAP[lang][:5]).format(t=r.choice(HALF_T[lang]))
        add3(lang, u, first, step("set_setting", {"key": "cores", "value": h}), f"cores = {h}",
             r.choice(HALF_A[lang]).format(n=n, h=h))
    for i in range(28):  # a folder, then its (first) file
        lang = r.choice(("it", "en"))
        d = r.choice(DIRS)
        fs = sorted(r.sample(LS_FILES, r.choice([1, 2, 3])))
        b = r.choice(LS_BODY)
        u = r.choice(WRAP[lang][:5]).format(t=r.choice(LS_T[lang]).format(d=d))
        add3(lang, u, step("ls", {"path": d}, "".join(f + "\n" for f in fs)), step("cat", {"path": f"{d}/{fs[0]}"}), b + "\n",
             r.choice(LS_A[lang]).format(d=d, f=fs[0], b=b), must=[d])


# vague change requests: (action, it, en, question it, question en)
VAGUE = [("save", ["salvalo in un file", "mettilo in un file per favore", "scrivilo da qualche parte", "tienimelo in un file", "buttalo in un file"],
          ["put that in a file", "save that somewhere for me", "keep it in a file", "write that down in a file", "dump it to a file"],
          ["In quale file lo salvo?", "Dove lo scrivo? Dimmi il percorso del file.", "Va bene: in quale file?"],
          ["Which file should I save it in?", "Where should I write it? Give me the file path.", "Sure: which file?"]),
         ("delete", ["cancellami quel file lì", "elimina quello", "toglimi di mezzo quel documento", "via quel file"],
          ["delete that file", "remove that one", "get that document out of the way", "trash it"],
          ["Quale file devo cancellare? Dimmi il percorso.", "Quale file intendi?"], ["Which file should I delete? Give me the path.", "Which file do you mean?"]),
         ("setting", ["mettilo a 0.4", "abbassalo un po'", "cambia quel valore", "rimettilo come prima"],
          ["set it to 0.4", "turn it down a bit", "change that value", "put it back the way it was"],
          ["Quale impostazione devo cambiare, e a che valore?", "Cosa intendi? Dimmi l'impostazione e il valore."],
          ["Which setting should I change, and to what value?", "What do you mean? Tell me the setting and the value."]),
         ("folder", ["fammi una cartella", "crea una cartella nuova"], ["make me a folder", "create a new folder"],
          ["Come la chiamo, e dove?", "Che percorso deve avere la cartella?"], ["What should I call it, and where?", "What path should the folder have?"]),
         ("note", ["buttami giù una nota", "annotami questa cosa"], ["write a note", "note this down for me"],
          ["Cosa scrivo, e in quale file?", "Cosa devo annotare, e dove?"], ["What should I write, and in which file?", "What should I note, and where?"])]
READ_CTX = [("meminfo", {}, {"it": "quanta RAM libera c'è?", "en": "how much RAM is free?"}),
            ("uptime", {}, {"it": "da quanto è accesa?", "en": "how long has it been up?"}),
            ("cat", {"path": "/etc/hostname"}, {"it": "come si chiama la macchina?", "en": "what's the hostname?"})]


def ctx_read(r, lang):
    if r.random() < 0.5:
        f = r.choice(sorted(FILES))
        body = FILES[f]
        return T(("leggimi " if lang == "it" else "show me ") + f, [step("cat", {"path": f}, body)],
                 (f"Ecco {f}:\n" if lang == "it" else f"Here is {f}:\n") + body.strip()), body.strip()
    name, args, q = r.choice(READ_CTX)
    res = G.run(None, name, args, r)
    val = next((l for l in res.splitlines() if l.startswith("MemFree")), res.splitlines()[0]).replace("        ", " ")
    return T(q[lang], [step(name, args, res)], val), val


def ask_act(r, conv):
    for i in range(80):
        lang = r.choice(("it", "en"))
        act, it, en, qi, qe = r.choice(VAGUE)
        ctx, val = ctx_read(r, lang) if act == "save" or r.random() < 0.4 else (None, None)
        if act == "save" and ctx is None:
            continue
        u = r.choice(it if lang == "it" else en)
        q = r.choice(qi if lang == "it" else qe)
        pre = [ctx] if ctx else []
        if act == "save":
            p = f"{r.choice(DIRS)}/{r.choice(NAMES)}"
            b, call = r.choice([p, f"in {p}", f"{p} va bene" if lang == "it" else f"{p} is fine"]), step("write_file", {"path": p, "content": val})
        elif act == "delete":
            p = f"{r.choice(DIRS)}/{r.choice(LS_FILES)}"
            b, call = r.choice([p, f"quello in {p}" if lang == "it" else f"the one at {p}"]), step("rm", {"path": p})
        elif act == "setting":
            v = r.choice(["0.2", "0.3", "0.5", "0.6", "0.8"]) if "0.4" not in u else "0.4"
            b = (f"la temperatura, a {v}" if lang == "it" else f"the temperature, to {v}") if r.random() < 0.7 else (f"temperatura {v}" if lang == "it" else f"temperature {v}")
            call = step("set_setting", {"key": "temperature", "value": v})
        elif act == "folder":
            p = r.choice(DIRS) + r.choice(["/nuova", "/archivio", "/vecchi", "/2027"])
            b, call = r.choice([p, f"chiamala {p}" if lang == "it" else f"call it {p}"]), step("mkdir", {"path": p})
        else:
            p = f"{r.choice(DIRS)}/{r.choice(NAMES)}"
            c = r.choice(["chiamare il fabbro", "ritirare il pacco", "call the vet", "renew the insurance", "comprare le lampadine"])
            b, call = (f"scrivi '{c}' in {p}" if lang == "it" else f"write '{c}' in {p}"), step("write_file", {"path": p, "content": c})
        recs = [("answer", pre + [T(u, [], q)]), ("call", pre + [T(u, [], q), T(b, [call])])]
        conv.append(dict(fam="ask_act", cls="ask_user", cls2="multi_turn", lang=lang, text=u, must=[], expect="CHANGE", vague=True,
                         norw=False, recs=recs, prim=len(pre)))


ASK_ONLY = [(["aprimi quello di ieri", "fammi vedere quel file di prima"], ["open the one from earlier", "show me that file from before"],
             ["Quale file? Dimmi il percorso.", "Non so quale file intendi: mi dai il percorso?"], ["Which file? Give me the path.", "I don't know which file you mean: what's the path?"])]


def ask_only(r, conv):
    for i in range(50):
        lang = r.choice(("it", "en"))
        if r.random() < 0.8:
            act, it, en, qi, qe = r.choice(VAGUE)
            exp = "CHANGE"
        else:
            it, en, qi, qe = ASK_ONLY[0]
            exp = "READ"
        ctx = [ctx_read(r, lang)[0]] if r.random() < 0.5 else []
        u = r.choice(it if lang == "it" else en)
        conv.append(dict(fam="ask_user", cls="ask_user", lang=lang, text=u, must=[], expect=exp, vague=True, norw=False,
                         recs=[("answer", ctx + [T(u, [], r.choice(qi if lang == "it" else qe))])], prim=len(ctx)))


TERSE = [(["core", "core?", "🧮 core", "n. core?", "cpu quante"], ["cores", "core count", "🧮 cpus", "#cores?", "cpus how many"], ("cpuinfo", {})),
         (["ram", "🧠 ram libera", "mem libera?", "ram?"], ["ram", "🧠 ram free", "mem free?", "free ram?"], ("meminfo", {})),
         (["acceso da?", "⏱ acceso da quanto", "tempo di accensione?"], ["up how long?", "⏱ uptime", "uptime pls"], ("uptime", {}))]
TERSE_W = {"it": ["{q}", "{q}", "curiosità: {q}", "veloce: {q}", "{q} grazie"], "en": ["{q}", "{q}", "wondering: {q}", "quick one: {q}", "{q} ty"]}
POLITE = [("cat", {"path": "/etc/hostname"}, ["per caso sai come si chiama questo computer?", "mi diresti il nome host di questo sistema?", "sai qual è l'hostname qui?"],
           ["any idea what this computer is called?", "would you tell me this system's host name?", "do you know the hostname here?"]),
          ("cat", {"path": "/sys/class/block/vda/ro"}, ["il disco vda è protetto da scrittura?", "si può scrivere sul disco o è bloccato?", "vda è montato in sola lettura?"],
           ["is the vda disk write-protected?", "can the disk be written to or is it locked?", "is vda mounted read-only?"]),
          ("cat", {"path": "/proc/mounts"}, ["quali filesystem sono montati adesso?", "fammi vedere i mount attivi"], ["which filesystems are mounted now?", "show me the active mounts"]),
          ("cat", {"path": "/etc/passwd"}, ["che utenti ci sono su questa macchina?", "elencami gli account del sistema"], ["what user accounts exist on this machine?", "list the system accounts"])]
FOLLOW = [("cat", {"path": "/proc/meminfo"}, "meminfo", {}, {"it": ("quanta memoria ha in totale?", "e di quella quanta è libera ora?"), "en": ("how much memory in total?", "and how much of it is free right now?")}),
          ("cpuinfo", {}, "uptime", {}, {"it": ("che processore c'è?", "e da quanto è acceso?"), "en": ("which processor is in there?", "and how long has it been up?")}),
          ("uptime", {}, "cpuinfo", {}, {"it": ("da quanto gira la macchina?", "e quanti core ha?"), "en": ("how long has the box been running?", "and how many cores has it got?")}),
          ("meminfo", {}, "read_log", {"n": "10"}, {"it": ("quanta ram libera?", "bene, e il registro del kernel che riporta?"), "en": ("free ram?", "fine, and anything new in the kernel messages?")})]


def reads(r, conv):
    for i in range(40):  # terse and emoji read-only questions
        lang = r.choice(("it", "en"))
        it, en, (tool, args) = r.choice(TERSE)
        u = r.choice(TERSE_W[lang]).format(q=r.choice(it if lang == "it" else en))
        conv.append(dict(fam="read", cls="sysinfo", lang=lang, text=u, must=[], expect="READ", norw=True, recs=[("call", [T(u, [step(tool, args)])])]))
    for i in range(45):  # polite read-only questions about writable things
        lang = r.choice(("it", "en"))
        tool, args, it, en = r.choice(POLITE)
        u = r.choice(it if lang == "it" else en)
        conv.append(dict(fam="read", cls="unix_tree", lang=lang, text=u, must=[], expect="READ", norw=False, recs=[("call", [T(u, [step(tool, args)])])]))
    for i in range(20):  # a path with an emoji: show it
        lang = r.choice(("it", "en"))
        if r.random() < 0.5:
            d = r.choice(DIRS)
            u, c = f"{r.choice(['📁', '📂', '🗂️'])} {d}", step("ls", {"path": d})
        else:
            f = r.choice(sorted(FILES))
            u, c = f"{r.choice(['📄', '🗒️', '👀'])} {f}", step("cat", {"path": f})
        conv.append(dict(fam="read", cls="files_read", lang=lang, text=u, must=[], expect="READ", norw=True, recs=[("call", [T(u, [c])])]))
    for i in range(30):  # follow-ups after a read
        lang = r.choice(("it", "en"))
        t1, a1, t2, a2, q = r.choice(FOLLOW)
        res = G.run(None, t1, a1, r)
        u1, u2 = q[lang]
        ctx = [T(u1, [step(t1, a1, res)], next((l for l in res.splitlines() if re.match(r"MemTotal|MemFree|model name|\d", l)), res.splitlines()[0]).replace("\t", ""))]
        conv.append(dict(fam="read", cls="multi_turn", lang=lang, text=u2, must=[], expect="READ", norw=False,
                         recs=[("call", ctx + [T(u2, [step(t2, a2)])])], prim=1))


SHELL_ON = [("think", "on", ["attiva il think", "fallo ragionare prima di rispondere", "voglio il ragionamento acceso"], ["switch thinking on", "make it reason before it answers", "I want think mode on"]),
            ("think", "off", ["basta ragionamento, spegnilo", "togli il think"], ["no more thinking, turn it off", "think mode off please"]),
            ("confidence", "off", ["smetti di farmi le domande di confidenza", "niente più conferme di confidenza"], ["no more confidence prompts", "quit asking me the confidence question"]),
            ("constrain", "off", ["spegni la grammatica vincolata", "via il constrained decoding"], ["switch off the constrained grammar", "drop constrained decoding"]),
            ("spec", "off", ["niente decodifica speculativa", "spegni le bozze speculative"], ["no speculative decoding please", "switch the speculative drafts off"]),
            ("color", "off", ["spegni i colori della console"], ["no colours in the console please"])]
SHELL_N = [("compact", ["30", "40", "60", "70"], ["comprimi il contesto quando arriva al {v}%", "compattazione del contesto al {v} percento"], ["compress the context at {v}%", "compaction at {v} percent please"]),
           ("rounds", ["4", "8", "12", "20"], ["lasciagli fare {v} round di strumenti", "massimo {v} giri di tool"], ["let it do {v} tool rounds", "cap the tool rounds at {v}"]),
           ("seed", ["11", "99", "2024", "31337"], ["seme casuale {v}", "metti il seed {v}"], ["random seed {v} please", "seed it with {v}"]),
           ("slot", ["200", "300", "600"], ["lo slot memoria mettilo a {v}", "{v} token di slot memoria"], ["memory slot at {v} please", "give the memory slot {v} tokens"])]


def shell(r, conv):
    for i in range(55):
        lang = r.choice(("it", "en"))
        if r.random() < 0.25:
            s, vals = r.choice(v22.NOSET[lang])
            u = r.choice(v22.NOSET_T[lang]).format(s=s, v=r.choice(vals))
            conv.append(dict(fam="shell", cls="settings_shell", lang=lang, text=u, must=[], key=None, norw=False,
                             recs=[("answer", [T(u, [], r.choice(v22.NOSET_A[lang]))])]))
            continue
        if r.random() < 0.6:
            k, v, it, en = r.choice(SHELL_ON)
            u = r.choice(it if lang == "it" else en)
        else:
            k, vals, it, en = r.choice(SHELL_N)
            v = r.choice(vals)
            u = r.choice(it if lang == "it" else en).format(v=v)
        conv.append(dict(fam="shell", cls="settings_shell", lang=lang, text=u, must=[v] if v.isdigit() else [], key=k, norw=False,
                         recs=[("answer", [T(u, [], r.choice(v22.SHELL_A[lang]).format(k=k, v=v))])]))


def templates(seed=122):
    r, conv = random.Random(seed), []
    chains(r, conv); ask_act(r, conv); ask_only(r, conv); reads(r, conv); shell(r, conv)
    for i, c in enumerate(conv):
        c["cid"] = f"g{i:05d}"
        c.setdefault("prim", len(c["recs"][0][1]) - 1)
    return conv


def records(c, text=None, src="fix"):
    out = []
    for j, (kind, turns) in enumerate(c["recs"]):
        turns = json.loads(json.dumps(turns))
        if text:
            turns[c["prim"]]["user"] = text
            for t in turns[c["prim"] + 1:]:
                if t["user"] == c["text"]:
                    t["user"] = text
            if c["fam"] == "chained":
                for t in turns:
                    t["user"] = text
        cls = c.get("cls2", c["cls"]) if j == 1 and c["fam"] == "ask_act" else c["cls"]
        out.append({"id": f"{c['cid']}.{j}.{kind}" + (".v24" if src == "llm" else ""), "cls": cls, "kind": kind, "lang": c["lang"],
                    "src": src, "conv": {"slot": None, "turns": turns}})
    return out


def cmd_gen(w):
    os.makedirs(w, exist_ok=True)
    conv = templates()
    v21.dump(conv, os.path.join(w, "conv.jsonl"))
    rng = random.Random(5)
    items = [dict(cid=c["cid"], cls=c["cls"], lang=c["lang"], text=c["text"], must=c["must"], ctx=c["recs"][0][1][:c["prim"]])
             for c in conv if not c["norw"]]
    rng.shuffle(items)
    rows, keys = [], []
    for i in range(0, len(items), K):
        ch = items[i:i + K]
        rows.append({"id": f"rw{i // K:04d}", "prompt": v21.rw_prompt(ch, rng, change=True), "temp": 0.8, "max_tok": 80 * len(ch) + 40})
        keys.append({"id": f"rw{i // K:04d}", "keys": [c["cid"] for c in ch]})
    v21.dump(rows, os.path.join(w, "rw_in.jsonl"))
    v21.dump(keys, os.path.join(w, "rw_items.jsonl"))
    print(json.dumps({"families": len(conv), "records": sum(len(c["recs"]) for c in conv), "by_fam": Counter(c["fam"] for c in conv),
                      "to_rewrite": len(items), "prompts": len(rows)}, default=str))


def rewrites(w, rwp):
    keys = {r["id"]: r["keys"] for r in v21.load(os.path.join(w, "rw_items.jsonl"))}
    got = {}
    for r in v21.load(rwp):
        ks = keys[r["id"]]
        for n, v in v21.parse_numbered(r["out"], len(ks)).items():
            got[ks[n - 1]] = v.strip().strip('"').strip()
    return got


def reject(c, t):
    a, b = v21.wset(c["text"]), v21.wset(t)
    if not t or len(t) > 400:
        return "empty_or_long"
    if a and len(a & b) / len(a | b) >= 0.85:
        return "copy"
    if any(m not in t for m in c["must"]):
        return "lost_value"
    if set(PATH.findall(t)) - set(PATH.findall(c["text"])):
        return "new_path"
    if c.get("vague") and (PATH.search(t) or re.search(r"\d", t) and not re.search(r"\d", c["text"])):
        return "not_vague"
    if c.get("kw") and not re.search(c["kw"], t, re.I):
        return "lost_source"
    if c["fam"] == "shell" and c.get("key") and not re.search(v22.SHELL_KW[c["key"]], t, re.I):
        return "shell_key"
    if c["fam"] == "chained" and c["recs"][1][1][-1]["steps"][-1]["call"]["name"] == "set_setting" and not re.search(r"met|half|halv|1/2|dimezz", t, re.I):
        return "lost_half"
    return None


def cmd_judge_in(w, rwp):
    conv = {c["cid"]: c for c in v21.load(os.path.join(w, "conv.jsonl"))}
    got, st, items = rewrites(w, rwp), Counter(), []
    for cid, t in got.items():
        c = conv[cid]
        why = reject(c, t)
        st[why or "pass_filters"] += 1
        if why or "expect" not in c:
            continue
        ctx = c["recs"][0][1][:c["prim"]]
        items.append(dict(key=cid, text=t, ctx=ctx))
        items.append(dict(key=cid + "#orig", text=c["text"], ctx=ctx))
    random.Random(3).shuffle(items)
    rows, keys = [], []
    for i in range(0, len(items), K):
        ch = items[i:i + K]
        rows.append({"id": f"ro{i // K:04d}", "prompt": v22.ro_prompt(ch), "temp": 0, "max_tok": 8 * len(ch) + 16})
        keys.append({"id": f"ro{i // K:04d}", "keys": [c["key"] for c in ch]})
    v21.dump(rows, os.path.join(w, "ro_in.jsonl"))
    v21.dump(keys, os.path.join(w, "ro_items.jsonl"))
    print(json.dumps({"rewrites": len(got), "filters": st, "judge_items": len(items), "prompts": len(rows)}))


def cmd_build(w, rwp, rop, basep, outp, statp=None):
    import contam as CT
    import validate as V
    conv = v21.load(os.path.join(w, "conv.jsonl"))
    got, ro = rewrites(w, rwp), v22.read_ro(w, rop)
    st, new, ex = Counter(), [], []
    for c in conv:
        t = got.get(c["cid"])
        why = None if c["norw"] or t is None else reject(c, t)
        use = t is not None and not c["norw"] and why is None
        if use and "expect" in c:
            st[f"judge_orig_{c['expect']}_{ro.get(c['cid'] + '#orig')}"] += 1
            if ro.get(c["cid"]) != c["expect"]:
                st["judge_reject"] += 1
                ex.append(("judge_reject", c["fam"], t, ro.get(c["cid"])))
                use = False
        st["rewrite_kept" if use else "template"] += 1
        new.append((c, records(c, t, "llm") if use else records(c)))
    ev = [json.loads(l) for f in ("eval_test.jsonl", "eval_dev.jsonl") for l in open(os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", f))]
    es = CT.EvalSide([c["text"] for c in ev] + [t["user"] for c in ev for t in c["ctx"]], extra_entities=CT.eval_entities())
    t3 = CT.T300()
    keep = []
    for c, rs in new:
        why = next((y for x in rs for y in (es.leak_rec(x), t3.leak_rec(x)) if y), None)
        if why:
            st[f"leak_{c['fam']}"] += 1
            ex.append(("leak", c["fam"], c["text"], str(why)))
            continue
        bad = [V.check_record(x) for x in rs]
        if any(bad):
            st["validator_fail"] += 1
            ex.append(("validator", c["fam"], c["text"], str(bad)))
            continue
        keep.extend(rs)
    base = v21.load(basep)
    allr = base + keep
    res = {"stats": st, "new_records": len(keep), "new_llm": sum(x["src"] == "llm" for x in keep),
           "new_by_class_kind": Counter(f"{x['cls']} {x['kind']}" for x in keep), "base_records": len(base), "records": len(allr),
           "share_llm": round(sum(x["src"] == "llm" for x in allr) / len(allr), 4), "examples": ex[:80]}
    v21.dump(allr, outp)
    if statp:
        json.dump(res, open(statp, "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "gen":
        cmd_gen(a[1])
    elif a and a[0] == "judge-in":
        cmd_judge_in(a[1], a[2])
    elif a and a[0] == "build":
        cmd_build(*a[1:7])
    elif a and a[0] == "replay":
        rows = v21.load(a[1])
        new = [x for x in rows if re.match(r"g\d{5}\.", x["id"])]
        base = [x for x in rows if not re.match(r"g\d{5}\.", x["id"])]
        k = int(a[a.index("--k") + 1]) if "--k" in a else len(new)
        out = new + random.Random(122).sample(base, k)
        if "--all" in a:  # stage c: every base answer record of these classes too (stage b wrote on chat and shell asks)
            cls = set(a[a.index("--all") + 1].split(","))
            have = {x["id"] for x in out}
            cl = {x["id"]: x["cls"] for x in v21.load(a[a.index("--train") + 1])}  # the export has no class: TRAIN has
            out += [x for x in base if x["id"] not in have and x["id"].split(".")[2] == "answer" and cl.get(x["id"]) in cls]
        random.Random(1).shuffle(out)
        v21.dump(out, a[2])
        print(f"{len(new)} new + {len(out) - len(new)} base records -> {a[2]}")
    elif a and a[0] == "count":
        print(json.dumps(Counter(f"{x['cls']} {x['kind']} {x['src']}" for x in v21.load(a[1]) if x["id"].startswith("g")), indent=1))
    else:
        sys.exit(__doc__)
