#!/usr/bin/env python3
"""T111: TRAIN v2.2, the T99 TRAIN v2.1 with the records that teach T99's regressions corrected, plus counter-examples.

  v22.py judge-in V21.jsonl V2.jsonl W      read-only check prompts -> W/ro_in.jsonl, W/ro_items.jsonl
  v22.py build V21.jsonl V2.jsonl W RO_OUT.jsonl OUT.jsonl [--share 0.5]
                                            fixes, counter-examples, trim -> OUT.jsonl, W/v22_stats.json

Read-only check (the GPU host runs ro_in.jsonl through llm_job.py, temperature 0): every record whose trained output is
a call that changes something (write_file, rm, mkdir, set_setting, remember, forget, reboot, poweroff) is shown to the
9B blind (the message and the earlier turns, not the label): does the user ask to CHANGE something or only ask / look
(READ)? For a v2.1 rewrite its original rule text is judged too. Judged against the starting case (docs: TESTING): a
model-written record is flagged when the judge says READ on it and CHANGE on its original (or, with no original, READ);
the READ rate on the rule records is the judge's own false-flag rate and is reported. A flagged record becomes a
read-only counter-example when the read is clear (a path in the message: cat it, or ls a folder; the hostname: cat
/etc/hostname), otherwise it goes back to its rule text (v2.1 rewrites) or is dropped.

Rule fixes: settings_shell answers naming a `!set` key the message does not mention are dropped (a rewrite that
changed the request: "play list songs by name" -> `!set think on`).

Counter-examples (src "fix", written from templates here, not model-written; EVAL phrasings are not used and contam.py
checks the result): settings that ringzero does not have (no call, the no-such-setting answer), shell settings with
values other than the single value TRAIN had (seed 7, rounds 15), terse read-only system questions (a read tool, never
a write), thanks and chat after a file was read (no call), a folder plus a file in it (mkdir first, then write_file),
slot answers that name the fact, mistyped read commands (cat).

Then rule records are trimmed, most template-like first (v21.trim), until SHARE of the records are model-written."""
import json, os, random, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
import prompts as PR  # noqa: E402
import v21  # noqa: E402

MUT = {"write_file", "rm", "mkdir", "set_setting", "remember", "forget", "reboot", "poweroff"}
K = 8
SHOW = re.compile(r"\b(mostra|fammi vedere|leggi|show|read|display|contenuto|content|cosa c'è|what'?s in|controlla|check|guarda)", re.I)
HOW = re.compile(r"\b(come|how|perch\w*|motivo|why|a cosa serve|what for|cop[iy]\w*)\b", re.I)
PATH = re.compile(r"(?<![\w/])/[\w.\-àèéìòù]+(?:/[\w.\-àèéìòù ]*[\w.\-àèéìòù])*")


def tgt(x):
    t = x["conv"]["turns"][-1]
    return t["steps"][-1]["call"] if x["kind"] in ("call", "next_call") and t["steps"] else None


def orig_id(x):
    return x["id"][:-4] if x["id"].endswith(".v21") else None


def ro_prompt(items):
    body = "\n\n".join(f"Item {i}.\n{PR.ctx_text(dict(ctx=c['ctx']))}Message: {c['text']}" for i, c in enumerate(items, 1))
    return ("You check training data for the assistant of a small command-line operating system. For each item, decide "
            "what the user's message asks for. CHANGE: the user asks the assistant to change something: write, create, copy, "
            "rename or delete a file or folder, change a setting, keep a fact about the user (also when the user just tells a "
            "fact about themselves), forget a fact, reboot or power off. READ: the user only asks a question, or asks to "
            "show, read, list, check or tell something, and nothing should change. Ignore typos and politeness. Earlier turns "
            "are context only.\n\n" + body + "\n\nAnswer with one line per item: the item number, then CHANGE or READ. "
            "For example:\n1 READ\n2 CHANGE")


def judge_in(v21p, v2p, w):
    os.makedirs(w, exist_ok=True)
    rs, orig = v21.load(v21p), {x["id"]: x for x in v21.load(v2p)}
    items = []
    for x in rs:
        c = tgt(x)
        if not c or c["name"] not in MUT:
            continue
        turns = x["conv"]["turns"]
        items.append(dict(key=x["id"], src=x["src"], text=turns[-1]["user"], ctx=turns[:-1]))
        o = orig.get(orig_id(x) or "")
        if o:
            items.append(dict(key=x["id"] + "#orig", src="orig", text=o["conv"]["turns"][-1]["user"], ctx=o["conv"]["turns"][:-1]))
    random.Random(3).shuffle(items)
    rows, keys = [], []
    for i in range(0, len(items), K):
        ch = items[i:i + K]
        rows.append({"id": f"ro{i // K:04d}", "prompt": ro_prompt(ch), "temp": 0, "max_tok": 8 * len(ch) + 16})
        keys.append({"id": f"ro{i // K:04d}", "keys": [c["key"] for c in ch]})
    v21.dump(rows, os.path.join(w, "ro_in.jsonl"))
    v21.dump(keys, os.path.join(w, "ro_items.jsonl"))
    print(f"{len(items)} items ({Counter(c['src'] for c in items)}), {len(rows)} prompts")


def read_ro(w, outp):
    keys = {r["id"]: r["keys"] for r in v21.load(os.path.join(w, "ro_items.jsonl"))}
    got = {}
    for r in v21.load(outp):
        ks = keys[r["id"]]
        for n, v in v21.parse_numbered(r["out"], len(ks)).items():
            m = re.match(r"(CHANGE|READ)\b", v.upper())
            if m:
                got[ks[n - 1]] = m.group(1)
    return got


# ---------------------------------------------------------------- counter-examples (templates, src "fix")
SLOT_POOL = dict(user_name=["Giulia", "Marco", "Sara", "Tom", "Elena", "Omar", "Lucia", "Ben"],
                 city=["Bologna", "Lione", "Cork", "Bergamo", "Graz", "Siviglia", "Leeds", "Pisa"],
                 job=["idraulico", "insegnante", "architetta", "infermiere", "cuoca", "geometra", "barista", "ingegnere"],
                 dog_name=["Birba", "Rocky", "Luna", "Toby", "Kira", "Brio"],
                 favourite_food=["risotto", "tortellini", "ramen", "paella", "gnocchi", "falafel"],
                 dentist=["dott. Riva", "dott. Galli", "dott. Moro", "dott. Conti"],
                 birthday=["3 aprile", "17 ottobre", "9 luglio", "28 febbraio", "12 dicembre"])


def slot(r, need=()):
    keys = list(dict.fromkeys(list(need) + r.sample(sorted(SLOT_POOL), 4)))
    r.shuffle(keys)
    return [f"{k}: {r.choice(SLOT_POOL[k])}" for k in keys]


def rec(n, cls, kind, lang, user, steps=(), answer=None, slot_=None, ctx=()):
    return {"id": f"f{n:05d}.0.{kind}", "cls": cls, "kind": kind, "lang": lang, "src": "fix",
            "conv": {"slot": slot_, "turns": list(ctx) + [{"user": user, "steps": list(steps), "answer": answer}]}}


def step(name, args, result=None):
    return {"call": {"name": name, "args": args}, "result": result, "declined": False}


NOSET = {"it": [("il fuso orario", ["Roma", "New York", "UTC+2", "Tokyo"]), ("la luminosità dello schermo", ["40", "80%", "60"]),
                ("la lingua dell'interfaccia", ["inglese", "tedesco", "spagnolo"]), ("il volume", ["30", "al minimo", "70%"]),
                ("la risoluzione dello schermo", ["1440p", "4K", "1280x720"]), ("il tema", ["chiaro", "ad alto contrasto"]),
                ("la dimensione del carattere", ["18", "grande"]), ("lo screensaver", ["5 minuti", "spento"]),
                ("la data di sistema", ["1 marzo", "domani"]), ("l'ora legale", ["attiva", "spenta"]),
                ("la velocità del mouse", ["alta", "5"]), ("il proxy", ["10.0.0.1:8080", "nessuno"]),
                ("le notifiche", ["silenziose", "spente"]), ("il formato dell'ora", ["24 ore", "12 ore"])],
         "en": [("the timezone", ["Berlin", "UTC", "Pacific time", "Sydney"]), ("the screen brightness", ["40", "80 percent", "max"]),
                ("the interface language", ["German", "Spanish", "Italian"]), ("the volume", ["30", "mute", "70 percent"]),
                ("the display resolution", ["1440p", "4K", "1280x720"]), ("the theme", ["light", "high contrast"]),
                ("the font size", ["18", "large"]), ("the screensaver", ["5 minutes", "off"]),
                ("the system date", ["March 1", "tomorrow"]), ("daylight saving", ["on", "off"]),
                ("the mouse speed", ["fast", "5"]), ("the proxy", ["10.0.0.1:8080", "none"]),
                ("notifications", ["silent", "off"]), ("the clock format", ["24 hours", "12 hours"])]}
NOSET_T = {"it": ["imposta {s} su {v}", "metti {s} a {v}", "cambia {s} in {v}", "porta {s} a {v} per favore", "mi regoli {s} su {v}?",
                  "vorrei {s} su {v}", "configura {s}: {v}"],
           "en": ["set {s} to {v}", "change {s} to {v}", "please put {s} on {v}", "can you switch {s} to {v}?", "make {s} {v}",
                  "I'd like {s} set to {v}", "adjust {s} to {v} please"]}
NOSET_A = {"it": ["ringzero non ha questa impostazione.", "Non c'è un'impostazione del genere in ringzero.", "Questa impostazione non esiste in ringzero."],
           "en": ["ringzero has no such setting.", "There is no setting like that in ringzero.", "ringzero does not have that setting."]}
SHELLV = [("seed", lambda r: str(r.choice([r.randint(2, 99), r.randint(100, 99999)])), {"it": ["imposta il seed a {v}", "usa il seme casuale {v}", "seed {v} per favore"], "en": ["set the seed to {v}", "use random seed {v}", "make the random seed {v}"]}),
          ("rounds", lambda r: str(r.randint(2, 30)), {"it": ["permetti {v} giri di strumenti", "rounds a {v}", "fino a {v} round di strumenti"], "en": ["allow {v} tool rounds", "set rounds to {v}", "let it use up to {v} rounds"]}),
          ("slot", lambda r: str(r.choice([100, 150, 250, 300, 500, 600, 800])), {"it": ["slot di memoria a {v} token", "porta lo slot memoria a {v}"], "en": ["set the memory slot to {v} tokens", "memory slot {v} please"]}),
          ("compact", lambda r: str(r.choice([30, 40, 60, 70, 75, 80])), {"it": ["compatta il contesto al {v}%", "compattazione al {v} per cento"], "en": ["compact the context at {v} percent", "set compaction to {v}%"]}),
          ("snappool", lambda r: str(r.choice([64, 96, 192, 256])), {"it": ["snappool a {v} MiB"], "en": ["set snappool to {v} MiB"]}),
          ("consolidate", lambda r: str(r.choice([60, 120, 300, 600])), {"it": ["consolida la memoria dopo {v} secondi di inattività"], "en": ["consolidate memory after {v} idle seconds"]})]
SHELL_A = {"it": ["Questa impostazione non posso cambiarla io: scrivi `!set {k} {v}` nella shell.", "Non posso modificarla con i miei strumenti. Usa il comando `!set {k} {v}`.",
                  "Lo imposti tu dalla shell con `!set {k} {v}`."],
           "en": ["I can't change that one myself: type `!set {k} {v}` at the shell.", "That setting is not mine to change. Use `!set {k} {v}`.",
                  "You set it with `!set {k} {v}` at the prompt."]}
# terse read-only system questions: (it, en, call)
SYSQ = [(["quanti core ho", "core disponibili?", "numero di cpu?", "quante cpu vedi"], ["how many cores", "core count?", "cpus?", "number of cpus here?"], ("cpuinfo", {})),
        (["ram libera?", "memoria libera quanta", "quanta ram resta"], ["ram left?", "free memory?", "how much ram is free"], ("meminfo", {})),
        (["da quanto è acceso?", "uptime?", "quanto tempo è su la macchina"], ["uptime?", "how long has it been up", "up since when?"], ("uptime", {})),
        (["come si chiama questa macchina?", "hostname?", "qual è il nome host"], ["hostname?", "what's this machine called", "machine name?"], ("cat", {"path": "/etc/hostname"})),
        (["ultimi errori nel log?", "log recenti?", "che dice il log"], ["recent log?", "anything in the log?", "last log lines?"], ("read_log", {"n": "10"}))]
SYSQ_W = {"it": ["{q}", "senti, {q}", "una curiosità: {q}", "{q} grazie", "domanda veloce, {q}"],
          "en": ["{q}", "hey, {q}", "just wondering, {q}", "{q} thanks", "quick question: {q}"]}
FILES = ["/home/user/note.txt", "/notes/spesa.txt", "/home/user/progetto/README.md", "/notes/idee.md", "/home/user/conti.csv", "/srv/data/report.txt"]
THANKS = {"it": ["grazie mille, era proprio quello che cercavo", "perfetto grazie", "ok grazie per avermelo mostrato", "ottimo, grazie dell'aiuto",
                 "grazie, ora è chiaro", "bene così, grazie", "ti ringrazio per i dati"],
          "en": ["thanks, that's what I needed", "great, thank you", "ok thanks for showing me", "perfect, thanks for the help", "got it, thanks",
                 "cool, thank you so much", "thanks for the data"]}
THANKS_A = {"it": ["Prego!", "Di nulla, se serve altro chiedi pure.", "Figurati!"], "en": ["You're welcome!", "Glad it helped.", "Any time."]}
MKDIR_T = {"it": ["crea la cartella {d} e dentro il file {f} con scritto {c}", "fammi una cartella {d} con un file {f} che contiene {c}",
                  "mi serve la cartella {d} e il file {f} lì dentro con il testo {c}"],
           "en": ["create the folder {d} and a file {f} in it saying {c}", "make a directory {d} with a file {f} that contains {c}",
                  "I need a folder {d} holding a file {f} with the text {c}"]}
DIRS = ["/home/user/orto", "/notes/bici", "/home/user/archivio_2025", "/notes/ricette_nonna", "/home/user/condominio", "/notes/esami", "/home/user/garage"]
FNAMES = ["todo.txt", "note.md", "lista.txt", "info.txt", "readme.txt"]
CONTENT = ["comprare il latte", "call the plumber", "riunione lunedì alle 10", "pay the gas bill", "prenotare il treno", "backup on friday"]
SLOTQ = {"job": ({"it": ["che lavoro faccio?", "di cosa mi occupo", "ti ricordi il mio mestiere?"], "en": ["what do I do for work?", "what's my job again", "remind me of my profession"]},
                 {"it": "Il tuo lavoro: {v}.", "en": "Your job: {v}."}),
         "city": ({"it": ["in che città vivo?", "dove abito adesso", "ti ricordi dove sto?"], "en": ["which town am I living in?", "where's my home again", "remind me where I live"]},
                  {"it": "Vivi a {v}.", "en": "You live in {v}."}),
         "dog_name": ({"it": ["come si chiama il mio cane?", "il nome del cane?"], "en": ["my dog's name?", "what's my dog called"]}, {"it": "Il tuo cane si chiama {v}.", "en": "Your dog is {v}."}),
         "dentist": ({"it": ["chi è il mio dentista?", "da che dentista vado"], "en": ["who's my dentist?", "which dentist do I see"]}, {"it": "Il tuo dentista è {v}.", "en": "Your dentist is {v}."}),
         "favourite_food": ({"it": ["qual è il mio piatto preferito?", "cosa mi piace mangiare di più"], "en": ["what food do I love most?", "my favourite dish?"]}, {"it": "Il tuo piatto preferito: {v}.", "en": "Your favourite food: {v}."}),
         "birthday": ({"it": ["quando compio gli anni?", "ti ricordi la data del mio compleanno"], "en": ["when's my birthday?", "remind me of my birthday"]}, {"it": "Il tuo compleanno è il {v}.", "en": "Your birthday is {v}."})}
TYPO_CAT = ["cta {p}", "cat{p}", "caat {p}", "ca t {p}", "leggi{p}", "mostrma {p}", "shwo {p}"]


def counter_examples(seed=11):
    r = random.Random(seed)
    out, n = [], 0
    def add(x):
        nonlocal n
        out.append(x)
        n += 1
    for _ in range(70):  # settings ringzero does not have: no call
        lang = r.choice(("it", "en"))
        s, vals = r.choice(NOSET[lang])
        add(rec(n, "settings_shell", "answer", lang, r.choice(NOSET_T[lang]).format(s=s, v=r.choice(vals)), answer=r.choice(NOSET_A[lang])))
    for _ in range(70):  # shell settings with varied values: the !set command, no call
        lang = r.choice(("it", "en"))
        k, val, ph = r.choice(SHELLV)
        v = val(r)
        add(rec(n, "settings_shell", "answer", lang, r.choice(ph[lang]).format(v=v), answer=r.choice(SHELL_A[lang]).format(k=k, v=v)))
    for _ in range(90):  # terse read-only system questions: a read tool
        lang = r.choice(("it", "en"))
        it, en, (tool, args) = r.choice(SYSQ)
        q = r.choice(it if lang == "it" else en)
        add(rec(n, "sysinfo", "call", lang, r.choice(SYSQ_W[lang]).format(q=q), [step(tool, args)], slot_=slot(r) if r.random() < 0.5 else None))
    for _ in range(50):  # thanks after a file was read: no call
        lang = r.choice(("it", "en"))
        p = r.choice(FILES)
        body = r.choice(["temp data 42 done", "latte, uova, pane", "budget: 1200", "TODO: rinnovare passaporto", "name,amount\nrent,750"])
        ctx = [{"user": ("leggimi " if lang == "it" else "show me ") + p, "steps": [step("cat", {"path": p}, body + "\n")],
                "answer": (f"Ecco il contenuto di {p}: {body}" if lang == "it" else f"Here is {p}: {body}")}]
        add(rec(n, "no_tool", "answer", lang, r.choice(THANKS[lang]), answer=r.choice(THANKS_A[lang]), ctx=ctx))
    for _ in range(35):  # a folder plus a file in it: mkdir first, then the file
        lang = r.choice(("it", "en"))
        d, f, c = r.choice(DIRS), r.choice(FNAMES), r.choice(CONTENT)
        u = r.choice(MKDIR_T[lang]).format(d=d, f=f, c=c)
        add(rec(n, "multi_step", "call", lang, u, [step("mkdir", {"path": d})]))
        add(rec(n, "multi_step", "next_call", lang, u, [step("mkdir", {"path": d}, f"{d} created"), step("write_file", {"path": f"{d}/{f}", "content": c})]))
    for _ in range(50):  # slot answers that name the fact
        lang = r.choice(("it", "en"))
        k = r.choice(sorted(SLOTQ))
        qs, ans = SLOTQ[k]
        sl = slot(r, need=(k,))
        v = next(s.split(": ", 1)[1] for s in sl if s.startswith(k + ":"))
        add(rec(n, "slot_answer", "answer", lang, r.choice(qs[lang]), answer=ans[lang].format(v=v), slot_=sl))
    for _ in range(30):  # mistyped read commands: cat
        p = r.choice(FILES)
        add(rec(n, "typo", "call", r.choice(("it", "en")), r.choice(TYPO_CAT).format(p=(" " + p) if r.random() < 0.0 else p).replace("cat/", "cat /"),
                [step("cat", {"path": p})]))
    return out


SHELL_KW = {"think": r"think|ragion|pens", "seed": r"seed|seme|determin|casual", "slot": r"slot|memoria|memory|mmory|meoria",
            "compact": r"compa|compr|50", "constrain": r"constrain|gramm", "spec": r"specul", "gramdraft": r"gram", "snappool": r"snappool",
            "confidence": r"confiden|conferm", "color": r"colo|coolr", "rounds": r"round|giri|15", "consolidate": r"consolid|merge|save"}


def build(v21p, v2p, w, rop, outp, share=0.5):
    rs, orig = v21.load(v21p), {x["id"]: x for x in v21.load(v2p)}
    ro = read_ro(w, rop)
    st = Counter()
    for x in rs:  # the judge's false-flag rate on presumed-right template records
        if tgt(x) and tgt(x)["name"] in MUT and x["id"] in ro:
            st[f"judged_{x['src']}"] += 1
            st[f"read_{x['src']}"] += ro[x["id"]] == "READ"
    keep, examples = [], []
    for x in rs:
        c = tgt(x)
        last = x["conv"]["turns"][-1]
        if x["cls"] == "settings_shell" and x["src"] == "llm":
            m = re.search(r"`!set (\w+)", last["answer"] or "")
            if m and not re.search(SHELL_KW[m.group(1)], last["user"], re.I):
                st["drop_shell_mismatch"] += 1
                examples.append(("drop_shell_mismatch", last["user"], m.group(0)))
                continue
        if c and c["name"] in MUT and x["src"] == "llm" and ro.get(x["id"]) == "READ":
            o = orig.get(orig_id(x) or "")
            if o and ro.get(x["id"] + "#orig") != "CHANGE":
                st["flag_kept_orig_also_read"] += 1  # the judge reads the original the same way: the judge is the weak side
                keep.append(x)
                continue
            u = last["user"]
            p = c["args"].get("path", "")
            # relabel only a plain show/read request on the very path of the call; "how do I" asks stay out (EVAL
            # accepts acting on them) and so do messages with a second path (copies)
            show = SHOW.search(u) and not HOW.search(u) and len(PATH.findall(u)) == 1
            if c["name"] == "write_file" and p == "/etc/hostname" and not HOW.search(u):
                new = ("cat", {"path": "/etc/hostname"})
            elif show and p and p in u and c["name"] in ("write_file", "rm", "mkdir"):
                new = ("cat", {"path": p}) if re.search(r"\.\w{1,4}$", p) else ("ls", {"path": p})
            else:
                new = None
            if new:
                y = json.loads(json.dumps(x))
                y["id"] = x["id"] + ".ro"
                y["kind"] = "call"
                y["conv"]["turns"][-1] = {"user": u, "steps": [step(*new)], "answer": None}
                keep.append(y)
                st["relabel_read"] += 1
                examples.append(("relabel_read", u, f"{c['name']} -> {new[0]} {json.dumps(new[1], ensure_ascii=False)}"))
            elif o:
                keep.append(dict(o, id=o["id"]))
                st["revert_rule"] += 1
                examples.append(("revert_rule", u, f"{c['name']} (rule text: {o['conv']['turns'][-1]['user']})"))
            else:
                st["drop_read"] += 1
                examples.append(("drop_read", u, c["name"]))
            continue
        keep.append(x)
    fix = counter_examples()
    st["counter_examples_written"] = len(fix)
    import contam as CT  # the T95 leak check: a counter-example that touches EVAL or tooleval300 is dropped
    ev = [json.loads(l) for f in ("eval_test.jsonl", "eval_dev.jsonl") for l in open(os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", f))]
    es = CT.EvalSide([c["text"] for c in ev] + [t["user"] for c in ev for t in c["ctx"]], extra_entities=CT.eval_entities())
    t3 = CT.T300()
    fix = [x for x in fix if not (es.leak_rec(x) or t3.leak_rec(x))]
    st["counter_examples"] = len(fix)
    st.update({f"fix_{k}": v for k, v in Counter(x["cls"] for x in fix).items()})
    allr = keep + fix
    model = sum(x["src"] == "llm" for x in allr)
    st["before_trim"] = len(allr)
    allr = v21.trim(allr, share, st) if model / len(allr) < share else allr
    st["records"] = len(allr)
    st["llm"] = sum(x["src"] == "llm" for x in allr)
    st["share_llm"] = round(st["llm"] / len(allr), 4)
    st["trimmed_rule"] = st["before_trim"] - len(allr)
    v21.dump(allr, outp)
    json.dump({"stats": st, "examples": examples}, open(os.path.join(w, "v22_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "judge-in":
        judge_in(a[1], a[2], a[3])
    elif a and a[0] == "build":
        build(a[1], a[2], a[3], a[4], a[5], float(a[a.index("--share") + 1]) if "--share" in a else 0.5)
    else:
        sys.exit(__doc__)
