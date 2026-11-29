#!/usr/bin/env python3
"""T95: the two disjoint worlds the data is written over: user files, names and values for EVAL and for TRAIN.

EVAL files are fixtures written on the run's disk (`ds2eval.py fixtures DIR`), so reads, rm questions and multi-turn
items meet real files in the OS; TRAIN files exist only in the scripted results. No user path, file stem or name of
one side is used by the other, nor any of tools/tooleval300.py (checked in build.py). System paths (/proc, /sys,
/etc, /dev, /bin, /demo, /var/lib/ringzero) are the OS's vocabulary and shared by both. Names come from the T75
vocabulary (tools/embft/gen_data.py), split in two halves."""
import os, random, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "embft"))
import gen_data as GD  # noqa: E402  (vocabulary lists only)

EVAL_FIX = {
    "/notes/ricetta tiramisu.txt": "mascarpone 500 g\nsavoiardi 300 g\ncaffè forte\n4 uova\ncacao amaro\n",
    "/notes/promemoria.txt": "rinnovare l'assicurazione entro il 12 dicembre\nportare la bici dal meccanico\npagare la rata del mutuo\n",
    "/notes/compleanni.txt": "Giada 14 marzo\nTommaso 2 agosto\nnonna Ines 30 settembre\n",
    "/notes/film.txt": "Blade Runner\nIl sorpasso\nArrival\nLa grande bellezza\n",
    "/notes/vecchie/appunti 2024.txt": "riunione condominio: tetto da rifare\npreventivo 4200 euro\n",
    "/home/user/viaggio.md": "# Viaggio a Lisbona\npartenza 3 maggio, volo alle 7:40\nhotel in Alfama, 4 notti\n",
    "/home/user/spese ottobre.csv": "voce,euro\naffitto,750\nbollette,96\nspesa,310\nbenzina,85\n",
    "/home/user/work-todo.txt": "send the Q4 slides to Priya\nbook the meeting room\nreview pull request 418\n",
    "/home/user/landlord.md": "meeting with the landlord on friday at 18:00\nthe boiler error code is E04\n",
    "/home/user/contatti.txt": "idraulico Ferri 347 112 9081\nveterinaria dott.ssa Gallo 0461 223344\n",
    "/home/user/numeri.txt": "12\n7\n31\n4\n19\n",
    "/home/user/config.json": '{"theme": "dark", "lang": "it", "retries": 3, "owner": "Ada"}\n',
    "/home/user/somma.py": "print(sum(range(1, 11)))\n",
    "/home/user/poesia.txt": "M'illumino d'immenso\n",
    "/home/user/build.log": "step 1 ok\nstep 2 ok\nstep 3 failed: missing header stdio.h\n",
    "/notes/vecchio.txt": "da cancellare\n",
    "/home/user/scratch.txt": "temp data 42\n",
    "/notes/vuota/": None,  # an empty folder (run-eval.sh makes it with mmd)
}
# /tmp is emptied at boot (unix-tree spec), so no fixture lives there; the first seeds used these paths (build.py remaps)
EVAL_MOVED = {"/tmp/build.log": "/home/user/build.log", "/tmp/vecchio.txt": "/notes/vecchio.txt",
              "/tmp/scratch.txt": "/home/user/scratch.txt", "/tmp/vuota": "/notes/vuota"}
EVAL_DIRS = ["/notes", "/home/user", "/tmp", "/notes/vecchie"]
# the eval user, seeded with /remember at the start of every run chunk (in the memory slot of fresh conversations)
EVAL_PERSONA = [("user_name", "Ada"), ("dog_name", "Fulmine"), ("city", "Trento"), ("job", "farmacista"),
                ("dentist", "dott. Pace"), ("favourite_food", "canederli"), ("birthday", "21 giugno")]

TRAIN_DIRS = ["/notes", "/home/user", "/tmp", "/home/user/docs", "/home/user/lavoro", "/home/user/scuola",
              "/srv/data", "/home/user/code", "/notes/casa", "/home/marco", "/home/giulia", "/opt/data", "/mnt/usb",
              "/home/user/musica", "/notes/2025", "/home/user/archive"]
TRAIN_STEMS = """lista regali|budget|note riunione|elenco libri|workout|shopping list|packing list|meeting notes|ricette|
giardino|tagliando auto|invoices|bollette|vocabolario|esercizi|diario|weekly plan|recipes|bookmarks|ideas|inventario|
orari treni|letture estate|piano studio|turni|appunti lezione|grocery|reading log|travel plan|guest list|playlist|
password hints|spese casa|elenco attrezzi|serie tv|notes|changelog|report|draft|backup list|errori|todo casa|
promemoria medico|lista invitati|menu settimana|progetto tesi|quotes|wishlist|habits|appunti chimica|scadenze|
car notes|feedback|preventivo|ordine|minutes|contacts old|links|piante|esami|allenamento""".replace("\n", "").split("|")
EXTS = [".txt", ".txt", ".txt", ".md", ".csv", ".log", ".json"]

ALL_F, ALL_M = GD.NAMES_F, GD.NAMES_M
_h = lambda s: zlib.crc32(s.encode()) & 1  # a stable half of a vocabulary list


def half(xs, side, key=lambda x: x if isinstance(x, str) else x[0]):
    out = [x for x in xs if _h(key(x)) == (1 if side == "eval" else 0)]
    return out or list(xs)


class World:
    def __init__(self, side, seed):
        self.side, self.rng = side, random.Random(seed)
        self.names = half(ALL_F + ALL_M, side)
        self.surnames = half(GD.SURNAMES, side)
        self.cities = half(GD.CITIES, side)
        self.pets = half(GD.PETNAMES, side)
        self.jobs = half(GD.JOBS, side)
        self.foods = half(GD.FOODS, side)
        self.hobbies = half(GD.HOBBIES, side)
        if side == "eval":
            self.files = {p: c for p, c in EVAL_FIX.items() if c is not None}
            self.dirs = EVAL_DIRS + ["/notes/vuota"]
            self.empty_dirs = ["/notes/vuota"]
        else:
            self.files, self.dirs, self.empty_dirs = {}, TRAIN_DIRS, ["/tmp/old", "/home/user/vuota", "/srv/data/cache"]

    def file(self, ext=None):
        """A user file of this side with its content (TRAIN invents one, EVAL picks a fixture)."""
        r = self.rng
        if self.side == "eval":
            ps = [p for p in self.files if not ext or p.endswith(ext)] or list(self.files)
            p = r.choice(ps)
            return p, self.files[p]
        stem = r.choice(TRAIN_STEMS)
        stem = stem.replace(" ", r.choice((" ", "_", "-", " "))) if " " in stem else stem
        p = f"{r.choice(TRAIN_DIRS)}/{stem}{ext or r.choice(EXTS)}"
        if p not in self.files:
            self.files[p] = self.content(p)
        return p, self.files[p]

    def new_path(self, ext=".txt"):
        """A path that does not exist yet (a write target)."""
        r = self.rng
        stems = ["oggi", "nota veloce", "memo", "bozza", "copia", "elenco", "summary", "out", "risultato", "appunto",
                 "lettera", "domande", "todo nuovo", "export", "dati"] if self.side == "eval" else [
            "pensieri", "note sparse", "quick note", "reminder", "lettera nonna", "output", "result", "spesa sabato",
            "idee app", "brainstorm", "mail draft", "verbale", "riassunto", "notes new", "todo2", "risposte", "lista"]
        d = r.choice(EVAL_DIRS[:3] if self.side == "eval" else TRAIN_DIRS)
        return f"{d}/{r.choice(stems).replace(' ', r.choice(('_', ' ', '-')))}{ext}"

    def content(self, p):
        r = self.rng
        if p.endswith(".csv"):
            rows = ["nome,quantita"] + [f"{r.choice(['viti', 'pile', 'cavi', 'mele', 'libri', 'bulbi', 'nastri'])},{r.randint(1, 40)}"
                                        for _ in range(r.randint(2, 5))]
            return "\n".join(rows) + "\n"
        if p.endswith(".json"):
            return '{"name": "%s", "count": %d, "active": %s}\n' % (r.choice(self.names), r.randint(1, 99), r.choice(("true", "false")))
        if p.endswith(".log"):
            return "".join(f"2026-{r.randint(1, 11):02d}-{r.randint(1, 28):02d} {r.randint(0, 23):02d}:{r.randint(0, 59):02d} "
                           f"{r.choice(['ok', 'started', 'warning: slow', 'error: timeout', 'done'])}\n" for _ in range(r.randint(2, 5)))
        lines = [r.choice(["chiamare %s" % r.choice(self.names), "comprare %s" % r.choice(["pane", "batterie", "carta", "olio", "caffè"]),
                           "finish the %s" % r.choice(["slides", "budget", "essay", "invoice"]), "visita il %d %s" % (r.randint(1, 28), r.choice(["marzo", "aprile", "luglio"])),
                           "remember %s's birthday" % r.choice(self.names), "pagare %d euro" % r.randint(10, 900),
                           "leggere capitolo %d" % r.randint(1, 20), "water the plants"]) for _ in range(r.randint(1, 4))]
        return "\n".join(lines) + "\n"

    def ls(self, d):
        es = sorted({p[len(d) + 1:].split("/")[0] + ("/" if "/" in p[len(d) + 1:] else "") for p in self.files if p.startswith(d + "/")})
        if not es and self.side == "train" and d not in self.empty_dirs:
            for _ in range(self.rng.randint(2, 5)):
                p = f"{d}/{self.rng.choice(TRAIN_STEMS).replace(' ', '_')}{self.rng.choice(EXTS)}"
                self.files.setdefault(p, self.content(p))
            return self.ls(d)
        out = []
        for e in es:
            c = self.files.get(d + "/" + e)
            out.append(e if e.endswith("/") or c is None else f"{e}  {len(c.encode())} B")
        return "\n".join(out) if out else "(empty directory)"
