#!/usr/bin/env python3
"""T118: TRAIN v2.3 = TRAIN v2.2 plus chained records (read a source, then write it to a file; list a folder, then read
its first file), for the chained class that T111's v2 lost against stock ("write the free memory to FILE" read FILE).

  v23.py build V22.jsonl OUT.jsonl STATS.json [--share 0.5]
  v23.py count FILE.jsonl                    chained records by kind and call sequence

TRAIN v2.2 has 286 chained records: 152 `cat` first calls (read a file, remember its first line; no next call), 70
`meminfo` first calls and 64 `meminfo, write_file` next calls. One source only, and no folder-then-file record. One
T111 relabel teaches the opposite ("Fammi vedere la memoria libera in FILE" -> cat FILE): dropped.

Added (src "fix", templates, never EVAL phrasings; contam.py's leak check drops any that touch EVAL or tooleval300):
each request becomes three records, the first call (read the source), the next call (write_file with the value read)
and the final answer after both results (no further call).
Sources: meminfo, cpuinfo (core count or model), uptime, /etc/os-release, /etc/hostname, /proc/version, a user file
(its first line). ringzero has no /proc/loadavg, so it is not a source. Folder then file: ls, then cat the first entry.
Then rule records are trimmed, most template-like first (v21.trim), until SHARE of the records are model-written."""
import json, os, random, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
import gen as G  # noqa: E402
import v21  # noqa: E402

N_WRITE, N_LS = 130, 40


def rec(n, kind, lang, user, steps, answer=None):
    return {"id": f"c{n:05d}.0.{kind}", "cls": "chained", "kind": kind, "lang": lang, "src": "fix",
            "conv": {"slot": None, "turns": [{"user": user, "steps": steps, "answer": answer}]}}


def step(name, args, result=None):
    return {"call": {"name": name, "args": args}, "result": result, "declined": False}


USERF = {"/home/user/lavori/turni.txt": "lunedì mattina\nmartedì pomeriggio\n", "/notes/frigo.txt": "latte\nburro\nmele\n",
         "/srv/data/clienti.csv": "nome,citta\nrossi,parma\n", "/home/user/viaggi/tappe.md": "# tappe\nvienna, praga\n",
         "/notes/palestra.txt": "squat 3x8\npanca 3x10\n", "/opt/data/soglie.cfg": "max_temp=82\nmin_fan=30\n",
         "/home/user/scuola/compiti.txt": "esercizi pag. 40\nleggere cap. 3\n", "/mnt/usb/backup/elenco.txt": "foto_2023.zip\nmusica.tar\n"}
# (what, IT name, EN name, step, value read from the result)
def sources(r):
    mem = G.meminfo(r)
    cpu, ncores = G.cpuinfo(r)
    up = G.uptime(r)
    model = next(l.split(": ", 1)[1] for l in cpu.splitlines() if l.startswith("model name"))
    f = r.choice(sorted(USERF))
    return [
        ("mem", r.choice(["la memoria libera", "la RAM libera", "quanta memoria è libera", "la memoria disponibile"]),
         r.choice(["the free memory", "the free RAM", "how much memory is free", "the available memory"]),
         step("meminfo", {}, mem), next(l for l in mem.splitlines() if l.startswith("MemFree")).replace("        ", " ")),
        ("cores", r.choice(["il numero di core", "quanti core ci sono", "il numero di cpu"]),
         r.choice(["the number of cores", "how many cores there are", "the cpu count"]),
         step("cpuinfo", {}, cpu), f"cpu cores: {ncores}"),
        ("model", r.choice(["il modello della cpu", "il nome del processore"]), r.choice(["the cpu model", "the processor name"]),
         step("cpuinfo", {}, cpu), model),
        ("uptime", r.choice(["l'uptime", "da quanto è accesa la macchina", "il tempo di accensione"]),
         r.choice(["the uptime", "how long the machine has been up", "the time since boot"]),
         step("uptime", {}, up), up.strip()),
        ("osrel", r.choice(["la release del sistema", "il contenuto di /etc/os-release", "nome e versione del sistema"]),
         r.choice(["the OS release", "the contents of /etc/os-release", "the system name and version"]),
         step("cat", {"path": "/etc/os-release"}, 'NAME=ringzero\nVERSION="0.1.1 beta"\nID=ringzero\n'), 'NAME=ringzero\nVERSION="0.1.1 beta"\nID=ringzero'),
        ("host", r.choice(["l'hostname", "il nome della macchina"]), r.choice(["the hostname", "the machine name"]),
         step("cat", {"path": "/etc/hostname"}, "ringzero\n"), "ringzero"),
        ("kver", r.choice(["la versione del kernel", "la stringa di /proc/version"]), r.choice(["the kernel version string", "what /proc/version says"]),
         step("cat", {"path": "/proc/version"}, G.run(None, "cat", {"path": "/proc/version"}, r)), G.run(None, "cat", {"path": "/proc/version"}, r).strip()),
        ("file", f"la prima riga di {f}", f"the first line of {f}", step("cat", {"path": f}, USERF[f]), USERF[f].splitlines()[0]),
    ]


WRITE_T = {"it": ["salva {x} in {p}", "metti {x} nel file {p}", "annota {x} in {p}", "registra {x} su {p}", "mi scrivi {x} dentro {p}?",
                  "riporta {x} nel file {p}", "prendi {x} e scrivila in {p}", "puoi copiare {x} nel file {p}?", "voglio {x} dentro {p}",
                  "leggi {x} e salvala in {p}", "trascrivi {x} in {p}"],
           "en": ["save {x} in {p}", "put {x} into {p}", "log {x} to {p}", "can you store {x} in {p}?", "dump {x} into {p}",
                  "record {x} in the file {p}", "I need {x} written to {p}", "note down {x} in {p}", "copy {x} into the file {p}",
                  "grab {x} and save it to {p}", "look up {x} and put it in {p}"]}
WRAP = {"it": ["{t}", "{t}", "per favore {t}", "ciao, {t}", "{t}, grazie", "{t}, mi serve per dopo", "senti, {t} che poi lo guardo"],
        "en": ["{t}", "{t}", "please {t}", "hey, {t}", "{t}, thanks", "{t}, I need it later", "{t} so I can check it tomorrow"]}
DIRS = ["/home/user/misure", "/notes/sistema", "/srv/data/export", "/home/user/monitor", "/opt/data/log", "/mnt/usb/docs",
        "/notes/lavoro", "/home/user/musica"]
NAMES = ["stato.txt", "risorse.log", "info_sistema.txt", "dati.txt", "report-ram.txt", "snapshot.txt", "valori.md", "misura.txt",
         "check.txt", "sistema.log"]
LS_T = {"it": ["apri {d} e fammi vedere il primo file", "elenca {d} e leggi il primo", "dentro {d} c'è qualcosa? leggimi il primo file",
               "mostrami il primo file che trovi in {d}"],
        "en": ["list {d} and show me the first file", "open the first file you find in {d}", "what's the first file in {d}? read it to me",
               "check {d} and print the first file"]}
# after the last call of the chain: answer, no further call (TRAIN v2.2 has no multi-step final answer)
DONE_A = {"it": ["Fatto: ho scritto {v} in {p}.", "Ho salvato {v} nel file {p}.", "Fatto, {p} ora contiene: {v}"],
          "en": ["Done: I wrote {v} to {p}.", "Saved {v} in {p}.", "Done, {p} now contains: {v}"]}
LS_A = {"it": ["Il primo file in {d} è {f}. Contiene:\n{b}", "Ecco {f}, il primo file di {d}:\n{b}"],
        "en": ["The first file in {d} is {f}. It says:\n{b}", "Here is {f}, the first file in {d}:\n{b}"]}
LS_BODY = ["comprare il pane\nchiamare il tecnico", "riunione alle 10", "titolo,anno\nfilm muto,1927", "idea: app per le piante",
           "1. lavare l'auto\n2. pagare la bolletta", "bozza della lettera al condominio"]
LS_FILES = ["appunti.txt", "bozza.md", "elenco.csv", "idee.txt", "lista.txt", "nota.md"]


def chained(seed=118):
    r, out, n = random.Random(seed), [], 0
    for i in range(N_WRITE):
        lang = r.choice(("it", "en"))
        ss = sources(r)
        kind, it, en, src, val = ss[0] if r.random() < 0.3 else r.choice(ss[1:])  # free memory: the regressed family
        p = f"{r.choice(DIRS)}/{r.choice(NAMES)}"
        u = r.choice(WRAP[lang]).format(t=r.choice(WRITE_T[lang]).format(x=it if lang == "it" else en, p=p))
        u = u[0].upper() + u[1:] if r.random() < 0.3 else u
        first = dict(src, result=None)
        out.append(rec(n, "call", lang, u, [first]))
        out.append(rec(n, "next_call", lang, u, [src, step("write_file", {"path": p, "content": val})]))
        done = [src, step("write_file", {"path": p, "content": val}, f"wrote {len(val.encode())} bytes to {p}")]
        out.append(rec(n, "final_answer", lang, u, done, r.choice(DONE_A[lang]).format(p=p, v=val.splitlines()[0]))); n += 1
    for i in range(N_LS):
        lang = r.choice(("it", "en"))
        d = r.choice(DIRS)
        fs = sorted(r.sample(LS_FILES, r.randint(2, 4)))
        u = r.choice(WRAP[lang][:5]).format(t=r.choice(LS_T[lang]).format(d=d))
        body = r.choice(LS_BODY)
        out.append(rec(n, "call", lang, u, [step("ls", {"path": d})]))
        out.append(rec(n, "next_call", lang, u, [step("ls", {"path": d}, "".join(f + "\n" for f in fs)), step("cat", {"path": f"{d}/{fs[0]}"})]))
        done = [step("ls", {"path": d}, "".join(f + "\n" for f in fs)), step("cat", {"path": f"{d}/{fs[0]}"}, body + "\n")]
        out.append(rec(n, "final_answer", lang, u, done, r.choice(LS_A[lang]).format(d=d, f=fs[0], b=body))); n += 1
    return out


def count(rs):
    return Counter(f"{x['kind']} {','.join(s['call']['name'] for s in x['conv']['turns'][-1]['steps'])}" for x in rs if x["cls"] == "chained")


def build(v22p, outp, statp, share=0.5):
    rs = v21.load(v22p)
    st = Counter({"v22_records": len(rs), "v22_chained": sum(x["cls"] == "chained" for x in rs)})
    keep = [x for x in rs if not (x["cls"] == "chained" and x["id"].endswith(".ro") and re.search(r"memori|memory", x["conv"]["turns"][-1]["user"], re.I))]  # "show the free memory in FILE" -> cat FILE
    st["drop_chained_relabel"] = len(rs) - len(keep)
    fix = chained()
    st["chained_written"] = len(fix)
    import contam as CT
    ev = [json.loads(l) for f in ("eval_test.jsonl", "eval_dev.jsonl") for l in open(os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2", f))]
    es = CT.EvalSide([c["text"] for c in ev] + [t["user"] for c in ev for t in c["ctx"]], extra_entities=CT.eval_entities())
    t3 = CT.T300()
    bad = {x["id"].split(".")[0] for x in fix if es.leak_rec(x) or t3.leak_rec(x)}
    fix = [x for x in fix if x["id"].split(".")[0] not in bad]  # a chain is kept or dropped whole
    st["chained_kept"] = len(fix)
    allr = keep + fix
    st["before_trim"] = len(allr)
    allr = v21.trim(allr, share, st) if sum(x["src"] == "llm" for x in allr) / len(allr) < share else allr
    st["records"] = len(allr)
    st["llm"] = sum(x["src"] == "llm" for x in allr)
    st["share_llm"] = round(st["llm"] / len(allr), 4)
    st["trimmed_rule"] = st["before_trim"] - len(allr)
    v21.dump(allr, outp)
    res = {"stats": st, "chained_v22": count(rs), "chained_v23": count(allr), "trimmed_by_class": Counter(x["cls"] for x in keep + fix) - Counter(x["cls"] for x in allr)}
    json.dump(res, open(statp, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "build":
        build(a[1], a[2], a[3], float(a[a.index("--share") + 1]) if "--share" in a else 0.5)
    elif a and a[0] == "count":
        print(json.dumps(count(v21.load(a[1])), indent=1))
    else:
        sys.exit(__doc__)
