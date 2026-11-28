#!/usr/bin/env python3
"""T74/T75: (query, positive, hard negatives) triples for a contrastive fine-tune of Qwen3-Embedding-0.6B.

T75 pipeline, three stages (stage 2 needs a GPU host, the others are pure Python and deterministic):

  gen_data.py items OUT.jsonl [--seed N] [--personas N]
        stage 1: the memory side. Synthetic personas, and per class the items: a positive, 3 hard negatives (the
        class's trap), a plain-English description of what to ask, the tokens a query must keep (a host name, a
        relation, a person's name), the answer tokens it must not contain, and a few rule-written seed
        questions. Also the record texts that stage 2 may rewrite (notes.jsonl next to OUT).
  paraphrase.py ITEMS NOTES OUT_DIR                    (tools/embft/paraphrase.py, GPU host)
        stage 2: a local model writes user messages for every item in given registers and languages, and a
        second wording for record texts.
  gen_data.py build ITEMS PARA_DIR OUT_DIR [--seed N]
        stage 3: queries = the model's messages + the seeds + rule noise (typos, case, punctuation), each
        checked (must / avoid tokens, one sentence, no spoken fillers, no eval leak), record texts swapped for
        their rewrite with probability 1/2 on positives and negatives alike, exact and near-duplicates removed,
        every query template capped at 3% of the data, dev split by whole persona; then train.jsonl,
        dev.jsonl, stats.json and quality.json (tools/embft/quality.py).

One record per line: {"cls", "lang", "q", "pos", "neg": [3 texts], "persona", "tpl", "item", "style", "src"}; q is
the raw user message (train.py adds the kernel's "Instruct: ...\\nQuery:" prefix), pos and neg are index texts in
agentd's formats ([fact] key: value, [said] ..., [episode N] ..., [PATH] chunk, [manual: Title] ...).

The world's vocabulary (names, places, brands, files) is asserted disjoint from the T69 eval set at import.
Records that leak (check_disjoint.py rules, also against the style-shift set) are dropped and counted.
"""
import hashlib, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import check_disjoint as CD  # noqa: E402

# ---- vocabulary (asserted disjoint from the eval set below) ----
NAMES_F = ("Federica Valentina Martina Alessia Ilaria Beatrice Elisa Noemi Camilla Greta Viola Arianna Serena Debora "
           "Hannah Megan Chloe Zoe Olivia Emily Lucy Grace Priya Amara Ingrid Sofia Nadia Leila Mei Rosa").split()
NAMES_M = ("Simone Lorenzo Stefano Matteo Riccardo Nicola Gabriele Filippo Emanuele Pietro Jacopo Alberto Michele "
           "Oliver Jacob Ethan Ryan Owen Samuel Daniel Henry Rahul Kenji Tomasz Diego Omar Lars Felix Hugo").split()
SURNAMES = ("Fontana Ricci Mancini Lombardi Barbieri Conti Marino Greco Leone Longo Serra Fabbri Caruso Ferraro "
            "Pellegrini Santoro Walsh Novak Okafor Lindqvist Haddad Moreau Kowalski Brennan").split()
CITIES = ("Verona Padova Trieste Bari Lecce Perugia Ancona Genova Pisa Siena Udine Trento Bergamo Brescia Rimini "
          "Cagliari Palermo Catania Salerno Vienna Dublino Oslo Praga Berlino Lione Valencia Zurigo Leeds Bristol "
          "Glasgow Porto Gdansk Ghent").split()
PETNAMES = "Biscotto Nuvola Zeus Briciola Ombra Pepe Tobia Kira Argo Fiocco Brina Oreo Pippin Maple Juno Waffle".split()
PETS = (("cane", "dog"), ("gatto", "cat"), ("coniglio", "rabbit"), ("pappagallo", "parrot"), ("criceto", "hamster"))
JOBS = (("infermiera", "nurse"), ("ingegnere", "engineer"), ("cuoco", "cook"), ("avvocato", "lawyer"),
        ("farmacista", "pharmacist"), ("elettricista", "electrician"), ("grafica", "graphic designer"),
        ("veterinaria", "vet"), ("pilota", "pilot"), ("bibliotecaria", "librarian"), ("idraulico", "plumber"),
        ("commercialista", "accountant"), ("fisioterapista", "physiotherapist"), ("panettiere", "baker"),
        ("traduttrice", "translator"), ("autista di autobus", "bus driver"))
FOODS = (("lasagne", "lasagna"), ("risotto ai funghi", "mushroom risotto"), ("sushi", "sushi"), ("polpette", "meatballs"),
         ("tiramisu'", "tiramisu"), ("gnocchi", "gnocchi"), ("curry", "curry"), ("crostata", "jam tart"),
         ("pizza bianca", "white pizza"), ("ramen", "ramen"), ("parmigiana", "aubergine parmigiana"))
ALLERG = (("arachidi", "peanuts"), ("lattosio", "lactose"), ("crostacei", "shellfish"), ("polline", "pollen"),
          ("noci", "walnuts"), ("glutine", "gluten"), ("acari", "dust mites"), ("pelo di gatto", "cat hair"))
CARS = ("Renault Clio", "Skoda Octavia", "Peugeot 208", "Volkswagen Polo", "Kia Picanto", "Hyundai Kona",
        "Dacia Sandero", "Mazda CX-30", "Opel Corsa", "Seat Ibiza", "Citroen C3", "Suzuki Swift")
PHONES = ("Samsung Galaxy S23", "Xiaomi 13", "OnePlus 12", "Nokia G42", "Sony Xperia 10", "Honor Magic 6",
          "Fairphone 5")
HOBBIES = (("arrampicata", "climbing"), ("ceramica", "pottery"), ("scacchi", "chess"), ("fotografia", "photography"),
           ("nuoto", "swimming"), ("giardinaggio", "gardening"), ("chitarra", "guitar"), ("yoga", "yoga"),
           ("tango", "tango"), ("pittura", "painting"), ("birdwatching", "birdwatching"))
MONTHS = (("gennaio", "January"), ("febbraio", "February"), ("marzo", "March"), ("aprile", "April"), ("maggio", "May"),
          ("giugno", "June"), ("luglio", "July"), ("agosto", "August"), ("settembre", "September"),
          ("ottobre", "October"), ("novembre", "November"), ("dicembre", "December"))
DAYS = (("lunedi'", "Monday"), ("martedi'", "Tuesday"), ("mercoledi'", "Wednesday"), ("giovedi'", "Thursday"),
        ("venerdi'", "Friday"), ("sabato", "Saturday"), ("domenica", "Sunday"))
ISPS = ("Vodafone", "Iliad", "WindTre", "Tiscali", "Sky Wifi", "EOLO")
MUSIC = (("jazz", "jazz"), ("musica classica", "classical music"), ("rock anni 80", "80s rock"), ("podcast di storia", "history podcasts"),
         ("musica elettronica", "electronic music"), ("cantautori italiani", "Italian songwriters"))
STREAM = ("Netflix", "Disney+", "Prime Video", "RaiPlay", "Spotify", "Apple TV")
# relations: IT possessive, EN, fact-key prefix, gender, words a query may use for it
RELS = (("mia sorella", "my sister", "sister", "f", "sister sis sorella sorellina"),
        ("mio fratello", "my brother", "brother", "m", "brother bro fratello"),
        ("mia madre", "my mother", "mom", "f", "mother mom mum mama mamma madre"),
        ("mio padre", "my father", "dad", "m", "father dad papa papà padre"),
        ("il mio migliore amico", "my best friend", "friend", "m", "friend buddy amico"),
        ("la mia collega", "my colleague", "colleague", "f", "colleague coworker co-worker collega"),
        ("mia nonna", "my grandmother", "grandma", "f", "grandma grandmother granny gran nonna"),
        ("mio zio", "my uncle", "uncle", "m", "uncle zio"),
        ("mia cugina", "my cousin", "cousin", "f", "cousin cugina"),
        ("il mio vicino", "my neighbour", "neighbour", "m", "neighbour neighbor vicino"),
        ("mia figlia", "my daughter", "daughter", "f", "daughter figlia"),
        ("mio suocero", "my father-in-law", "father_in_law", "m", "father-in-law suocero in-law"))
DIRS = ("/data", "/srv/docs", "/home/archivio", "/mnt/usb", "/opt/lavoro", "/home/docs", "/var/notes")


def _vocab():
    out = set(NAMES_F + NAMES_M + SURNAMES + CITIES + PETNAMES + list(ISPS) + list(STREAM))
    for x in CARS + PHONES + ISPS + STREAM:
        out |= set(x.split())
    return {w for w in out if w[:1].isupper()}


_clash = _vocab() & CD.eval_caps()
assert not _clash, f"vocabulary shared with the eval set: {sorted(_clash)}"


class Persona:
    def __init__(self, rng, pid):
        self.rng, self.pid = rng, pid
        self.user = rng.choice(NAMES_F + NAMES_M)
        self.surname = rng.choice(SURNAMES)
        self.rels, used = [], {self.user}
        for it, en, key, sex, words in rng.sample(RELS, 6):
            nm = rng.choice([n for n in (NAMES_F if sex == "f" else NAMES_M) if n not in used])
            used.add(nm)
            self.rels.append({"it": it, "en": en, "key": key, "sex": sex, "words": words.split(), "name": nm,
                              "city": rng.choice(CITIES), "job": rng.choice(JOBS), "phone": rng.choice(PHONES),
                              "bday": (rng.randint(1, 28), rng.choice(MONTHS))})
        self.city, self.job = rng.choice(CITIES), rng.choice(JOBS)
        self.bday = (rng.randint(1, 28), rng.choice(MONTHS))
        self.pet = (rng.choice(PETS), rng.choice(PETNAMES))
        self.ep = rng.randint(5, 60)

    def episode(self):
        self.ep += 1
        return f"[episode {self.ep}]"


def di(rel_it):
    """'di' + the relation, the article joined: di mia sorella, del mio vicino, della mia collega."""
    return {"il ": "del ", "la ": "della "}.get(rel_it[:3], "di ") + (rel_it[3:] if rel_it[:3] in ("il ", "la ") else rel_it)


def da(rel_it):
    """'da' + the relation, the article joined: da mia sorella, dal mio vicino, dalla mia collega."""
    return {"il ": "dal ", "la ": "dalla "}.get(rel_it[:3], "da ") + (rel_it[3:] if rel_it[:3] in ("il ", "la ") else rel_it)


def possessive(rel_en):
    return rel_en + "'s"


def fact(rng, key, it, en, said_it=None, said_en=None):
    """One user record in one of agentd's formats, the wording and language picked at random."""
    said_it, said_en = said_it or it, said_en or en
    return rng.choice((f"[fact] {key}: {it}", f"[fact] {key}: {en}", f"[said] {said_it}", f"[said] {said_en}"))


def item(cls, p, pos, neg, ask, tpl, seeds=(), must=(), avoid=(), short=False, suffix=""):
    assert len(neg) == 3 and pos not in neg, (cls, tpl, pos, neg)
    return {"cls": cls, "persona": p if isinstance(p, int) else p.pid, "pos": pos, "neg": list(neg), "ask": ask,
            "tpl": tpl, "seeds": list(seeds), "must": [list(g) for g in must], "avoid": [a for a in avoid if a],
            "short": short, "suffix": suffix}


def generic(p, rng):
    return [f"{p.episode()} The user said hello and asked how the agent was doing.",
            f"{p.episode()} The user asked what time it was and the agent read the clock.",
            f"[fact] city: vivo a {p.city}", f"[fact] job: lavoro come {p.job[0]}",
            f"{p.episode()} Tool result: the command finished without output.",
            f"[said] {rng.choice(('oggi piove', 'nice weather today', 'sono stanco', 'long day at work'))}"]


# ---- per class: items ----

def user_attrs(p, rng):
    """(key, record, ask, avoid) for attributes of the user."""
    (d, m), food, hob, al = p.bday, rng.choice(FOODS), rng.choice(HOBBIES), rng.choice(ALLERG)
    mus, st, gd = rng.choice(MUSIC), rng.choice(STREAM), rng.sample(DAYS, 2)
    bed = rng.choice((22, 23, 0, 1))
    return [
        ("job", fact(rng, "job", f"lavoro come {p.job[0]}", f"I work as a {p.job[1]}"), "what the user does for a living", p.job),
        ("birthday", fact(rng, "birthday", f"il mio compleanno e' il {d} {m[0]}", f"my birthday is {m[1]} {d}"),
         "the date of the user's own birthday", (m[0], m[1])),
        ("food", fact(rng, "favourite_food", food[0], food[1], f"il mio piatto preferito e' {food[0]}", f"my favourite dish is {food[1]}"),
         "the user's favourite food", food),
        ("hobby", fact(rng, "hobby", hob[0], hob[1], f"nel tempo libero faccio {hob[0]}", f"in my free time I do {hob[1]}"),
         "what the user does in their free time", hob),
        ("allergy", fact(rng, "allergy", f"allergia a {al[0]}", f"allergic to {al[1]}", f"sono allergico a {al[0]}", f"I'm allergic to {al[1]}"),
         "what the user is allergic to", al),
        ("music", fact(rng, "music", mus[0], mus[1], f"mentre lavoro ascolto {mus[0]}", f"I listen to {mus[1]} while I work"),
         "what music the user listens to while working", mus),
        ("streaming", fact(rng, "streaming", f"abbonamento a {st}", f"subscribed to {st}"), "which streaming service the user pays for", (st,)),
        ("gym", fact(rng, "gym_days", f"palestra il {gd[0][0]} e il {gd[1][0]}", f"gym on {gd[0][1]} and {gd[1][1]}"),
         "which days the user goes to the gym", (gd[0][0], gd[0][1])),
        ("bedtime", fact(rng, "bedtime", f"vado a letto verso le {bed}", f"I go to bed around {bed}:00"), "when the user usually goes to bed", ()),
        ("surname", fact(rng, "surname", f"il mio cognome e' {p.surname}", f"my surname is {p.surname}"), "the user's surname", (p.surname,)),
        ("city", fact(rng, "home_city", f"vivo a {p.city}", f"I live in {p.city}"), "which city the user lives in", (p.city,)),
    ]


def g_para(p, rng):
    A = user_attrs(p, rng)
    out = []
    for i in rng.sample(range(len(A)), 5):
        key, pos, ask, avoid = A[i]
        neg = rng.sample([a[1] for k, a in enumerate(A) if k != i], 3)
        out.append(item("para", p, pos, neg, ask, f"para:{key}", avoid=avoid))
    return out


def g_hub(p, rng):
    A = {a[0]: a for a in user_attrs(p, rng)}
    hubs = [f"{p.episode()} The user said hi and the agent greeted them back.",
            f"{p.episode()} The user asked a question and the agent answered it.",
            f"[/etc/motd] Welcome to {rng.choice(('box', 'casa', 'studio', 'lab'))}-{rng.randint(1, 9)}",
            f"{p.episode()} Tool result: the command finished without output.",
            f"{p.episode()} The user thanked the agent and said goodbye.",
            "[said] ok grazie", f"{p.episode()} The user asked the agent to repeat the last answer."]
    out = []
    for key in rng.sample(("surname", "city", "job", "hobby", "food", "streaming"), 3):
        _, pos, ask, avoid = A[key]
        out.append(item("hub", p, pos, rng.sample(hubs, 3), ask, f"hub:{key}", short=True, avoid=avoid))
    return out


def g_exact(p, rng):
    out = []
    hosts = [f"{rng.choice(('nas', 'srv', 'cam', 'pi', 'nuc', 'box'))}-{rng.randint(10, 99)}" for _ in range(4)]
    hosts = list(dict.fromkeys(hosts))
    while len(hosts) < 4:
        hosts.append(f"vm-{rng.randint(100, 999)}")
    ips = [f"10.{rng.randint(1, 250)}.{rng.randint(2, 250)}.{rng.randint(2, 250)}" for _ in hosts]
    role = [rng.choice(("the photo archive", "the backups", "home automation", "the media server", "the printer queue",
                        "the security cameras", "the git mirror", "the VPN")) for _ in hosts]
    recs = [rng.choice((f"[fact] host_{h.replace('-', '_')}: {h} ha indirizzo {ip}",
                        f"[fact] host_{h.replace('-', '_')}: {h} is at {ip} and runs {r}",
                        f"[said] {h} e' la macchina per {r}, IP {ip}",
                        f"{p.episode()} The agent pinged {h} at {ip}; it hosts {r}."))
            for h, ip, r in zip(hosts, ips, role)]
    tok = lambda h: [h, h.replace("-", " "), h.replace("-", ""), h.replace("-", "_")]
    for i, h in enumerate(hosts):
        neg = [r for k, r in enumerate(recs) if k != i]
        out.append(item("exact", p, recs[i], neg, f"details (address or role) of the machine called {h}", "exact:host",
                        seeds=[h, f"{h} ip", f"{h}?"], must=[tok(h)], avoid=[ips[i]]))
    scripts = list(dict.fromkeys(f"{rng.choice(('sync', 'deploy', 'pulizia', 'report', 'backup', 'rotate'))}_v{rng.randint(2, 9)}.sh"
                                 for _ in range(3)))
    jobs = ("copy photos to the NAS", "rotate the logs", "renew the certificates", "clean the download folder",
            "send the weekly report", "resize the camera pictures")
    srec = [rng.choice((f"{p.episode()} The user wrote {s} to {rng.choice(jobs)}.",
                        f"[said] {s} serve per {rng.choice(('copiare le foto', 'ruotare i log', 'pulire i download'))}",
                        f"[fact] script_{s.split('.')[0]}: {s} runs every night and {rng.choice(jobs).split(' ', 1)[1]}"))
            for s in scripts]
    for i, s in enumerate(scripts):
        neg = [r for k, r in enumerate(srec) if k != i] + recs[:3 - (len(scripts) - 1)]
        out.append(item("exact", p, srec[i], neg[:3], f"what the script {s} does", "exact:script",
                        seeds=[s, f"{s} what is it"], must=[[s, s.split(".")[0]]]))
    code = f"{rng.choice(('XR', 'TK', 'BZ', 'QF', 'MV'))}-{rng.randint(100, 990)}{rng.choice(('', 'S', 'X'))}"
    dev = rng.choice((("caldaia", "boiler"), ("lavatrice", "washing machine"), ("router", "router"), ("forno", "oven")))
    crec = rng.choice((f"[fact] {dev[1].replace(' ', '_')}: {dev[0]} modello {code}, assistenza 800 {rng.randint(100, 999)} {rng.randint(100, 999)}",
                       f"[said] the {dev[1]} is a {code}, the manual is in the kitchen drawer"))
    out.append(item("exact", p, crec, recs[:3], f"anything known about the device model {code}", "exact:code",
                    seeds=[code, f"{code} manual"], must=[[code, code.replace("-", " "), code.replace("-", "")]]))
    return out


FILEKINDS = ("recipe", "warranty", "gym", "trip", "lease", "service", "packing", "minutes")


def file_body(kind, rng):
    """(name, body, [(ask, avoid)])"""
    if kind == "recipe":
        dish = rng.choice(("lasagne", "crostata", "polpette", "focaccia", "minestrone"))
        fl, t, mins = rng.choice((200, 300, 400, 500)), rng.choice((160, 180, 200, 220)), rng.choice((20, 35, 45, 60))
        return (f"ricetta_{dish}.txt", f"{dish.capitalize()}: {fl} g di farina, 2 uova, un pizzico di sale. Forno a {t} gradi per {mins} minuti.",
                [(f"how much flour the {dish} recipe file needs", str(fl)), (f"the oven temperature in the saved {dish} recipe", str(t))])
    if kind == "warranty":
        num = f"800 {rng.randint(10, 99)} {rng.randint(100, 999)}"
        yrs = rng.choice((2, 3, 5))
        return ("garanzia_lavatrice.txt", f"Lavatrice acquistata il {rng.randint(1, 28)} {rng.choice(MONTHS)[0]}, garanzia di {yrs} anni, assistenza al numero {num}.",
                [("how long the washing machine warranty lasts", f"{yrs} anni"), ("the phone number for washing machine repairs", num)])
    if kind == "gym":
        a, b = rng.sample(DAYS, 2)
        return ("palestra.md", f"# Scheda palestra\n{a[0].capitalize()}: panca 4x8, squat 4x10. {b[0].capitalize()}: trazioni 3x6, stacchi 3x5. Istruttore: {rng.choice(NAMES_M)}.",
                [(f"what exercises the gym plan has for {b[1]}", "trazioni"), ("how many squat sets the gym plan has", "4x10")])
    if kind == "trip":
        c = rng.choice(CITIES)
        d1 = rng.randint(1, 20)
        return (f"viaggio_{c.lower()}.md", f"# Trip to {c}\nFlight out on the {d1}th, back on the {d1 + 6}th. Hotel near the station, breakfast included. Museum tickets booked for day 3.",
                [(f"when the user flies back from {c}", f"{d1 + 6}th"), (f"whether breakfast is included at the hotel in {c}", "")])
    if kind == "lease":
        rent = rng.choice((620, 680, 900, 1100))
        return ("contratto_affitto.txt", f"Contratto di locazione: canone {rent} euro al mese, deposito di tre mensilita', disdetta con sei mesi di preavviso.",
                [("how much notice the lease requires to move out", "sei mesi"), ("the monthly rent in the lease contract", str(rent))])
    if kind == "service":
        km = rng.choice((15000, 30000, 45000))
        return ("tagliando_auto.txt", f"Tagliando fatto a {km} km: cambio olio e filtri. Prossimo controllo freni tra {km + 15000} km. Officina in via {rng.choice(SURNAMES)} 4.",
                [("when the next brake check of the car is due", str(km + 15000)), ("what was done at the last car service", "")])
    if kind == "packing":
        return ("valigia.txt", "Da mettere in valigia: caricabatterie, adattatore per la presa, crema solare, medicine, due costumi.",
                [("whether the packing list includes a plug adapter", ""), ("what medicine-related item is on the packing list", "")])
    who = rng.choice(NAMES_F + NAMES_M)
    day = rng.choice(DAYS)
    return ("verbale_riunione.md", f"# Riunione di condominio\n- lavori al tetto approvati\n- prossima riunione {day[0]}\n- {who} raccoglie le quote",
            [("who collects the money according to the building meeting notes", who), ("what was approved at the building meeting", "")])


def g_pointer(p, rng):
    out = []
    d = rng.choice(DIRS)
    files = []
    for k in rng.sample(FILEKINDS, 3):
        name, body, asks = file_body(k, rng)
        files.append((f"{d}/{name}", body, asks))
    for i, (path, body, asks) in enumerate(files):
        pos = f"[{path}] {body}"
        base = path.rsplit("/", 1)[-1]
        ptr = rng.choice((f"{p.episode()} The agent read {path} aloud for the user.",
                          f"{p.episode()} The user asked the agent to open {path}."))
        ptr2 = rng.choice((f"[said] ho salvato le cose importanti in {base}", f"[fact] files: the notes are in {path}",
                           f"[said] I keep that stuff in {base}"))
        other = f"[{files[(i + 1) % 3][0]}] {files[(i + 1) % 3][1]}"
        for j, (ask, avoid) in enumerate(asks):
            out.append(item("pointer", p, pos, [ptr, ptr2, other], ask + " (it is written in one of the user's files)",
                            f"pointer:{base}:{j}", avoid=[avoid] if avoid else []))
    return out


# synthetic help sections in the manual's format, for a generic Unix-like system (not ringzero's manual)
HELP = {
    "print": [("Print a file", "how do I print a document, come stampo un file, print this", "`lp FILE` sends a file to the default printer; `lp -n 2 FILE` prints two copies."),
              ("Cancel a print job", "how do I stop printing, come annullo una stampa, cancel the print", "`cancel ID` removes a job from the queue; `lpstat -o` lists the queued jobs and their ids."),
              ("Choose the default printer", "which printer is used, come cambio stampante predefinita, set default printer", "`lpoptions -d NAME` makes NAME the default printer for every later job.")],
    "archive": [("Create an archive", "how do I make a tar file, come comprimo una cartella, pack a folder", "`tar czf out.tar.gz DIR` writes DIR into a gzip-compressed archive."),
                ("Extract an archive", "how do I unpack a tar.gz, come estraggo un archivio, open a zip", "`tar xzf FILE.tar.gz` extracts into the current directory; `unzip FILE.zip` for zip files."),
                ("List an archive", "what is inside this archive, cosa c'e' nell'archivio, show the files in a tar", "`tar tzf FILE.tar.gz` lists the members without extracting them.")],
    "schedule": [("Run a job every day", "how do I run a script daily, come pianifico uno script, schedule a task", "`crontab -e` opens the table; a line `0 7 * * * CMD` runs CMD at 07:00 every day."),
                 ("List scheduled jobs", "which jobs are scheduled, quali attivita' sono pianificate, show my cron", "`crontab -l` prints the current table; empty output means no job."),
                 ("Run a job once later", "run this in an hour, esegui tra un'ora, delay a command", "`at now + 1 hour` reads commands to run once, at that time.")],
    "users": [("Add a user", "how do I create an account, come aggiungo un utente, new user", "`useradd -m NAME` creates the user and the home directory; set the password with `passwd NAME`."),
              ("Change a password", "how do I change my password, come cambio la password, new password", "`passwd` asks for the old password and then the new one twice."),
              ("Remove a user", "delete an account, come elimino un utente, remove user", "`userdel -r NAME` removes the user and the home directory.")],
    "packages": [("Install a package", "how do I install a program, come installo un pacchetto, add software", "`pkg install NAME` downloads and installs NAME and its dependencies."),
                 ("Update the system", "how do I update everything, come aggiorno il sistema, upgrade packages", "`pkg upgrade` updates every installed package to the newest version."),
                 ("Remove a package", "uninstall a program, come disinstallo un pacchetto, remove software", "`pkg remove NAME` uninstalls NAME; its configuration files stay.")],
    "disks": [("Show free disk space", "how full is the disk, quanto spazio libero ho, disk usage", "`df -h` prints size, used and free space per mounted file system."),
              ("Find big folders", "what takes the most space, cosa occupa piu' spazio, biggest directories", "`du -sh *` prints the size of each entry of the current directory."),
              ("Mount a USB stick", "how do I open a usb drive, come monto una chiavetta, attach a disk", "`mount /dev/sdb1 /mnt/usb` makes the stick's files appear under /mnt/usb.")],
    "time": [("Set the time zone", "change the time zone, come cambio fuso orario, wrong time zone", "`timedatectl set-timezone Europe/Rome` sets the zone; the clock itself does not change."),
             ("Show the date", "what day is it, che giorno e' oggi, print the date", "`date` prints the current date and time in the local zone."),
             ("Sync the clock", "the clock is wrong, l'orologio e' sbagliato, sync time", "`timedatectl set-ntp true` keeps the clock in sync with network time servers.")],
    "network": [("Show the IP address", "what is my address, qual e' il mio ip, network address", "`ip addr` lists every interface with its addresses; the one under `inet` is the IPv4 address."),
                ("Test a connection", "is the internet working, la rete funziona, check connectivity", "`ping -c 3 HOST` sends three packets and prints the round-trip times and the loss."),
                ("See open ports", "which ports are listening, quali porte sono aperte, open sockets", "`ss -tlnp` lists the listening TCP sockets and the program behind each one.")],
    "processes": [("List running programs", "what is running, cosa sta girando, show processes", "`ps aux` lists every process with its owner, CPU and memory use; `top` shows them live."),
                  ("Stop a program", "kill a stuck program, come chiudo un programma bloccato, end a process", "`kill PID` asks the process to stop; `kill -9 PID` forces it."),
                  ("Run in the background", "keep a command running, lasciare un comando in esecuzione, background job", "`CMD &` starts CMD in the background; `jobs` lists it and `fg` brings it back.")],
    "permissions": [("Make a script executable", "why can't I run this script, permesso negato, chmod", "`chmod +x FILE` lets the owner and others execute FILE."),
                    ("Change the owner of a file", "give the file to another user, cambia proprietario, chown", "`chown NAME FILE` makes NAME the owner; `-R` does it for a whole directory."),
                    ("See who can read a file", "file permissions, chi puo' leggere il file, rwx", "`ls -l FILE` shows the permission bits: r read, w write, x execute, for owner, group and others.")],
    "logs": [("Follow a log live", "watch a log, seguire un log, tail -f", "`tail -f FILE` prints new lines of FILE as they are written; Ctrl+C stops."),
             ("Search the logs", "find an error in the logs, cercare negli errori, grep logs", "`grep -i error /var/log/syslog` prints every line that mentions an error."),
             ("Clear old logs", "logs take too much space, log troppo grandi, rotate logs", "`logrotate -f /etc/logrotate.conf` rotates and compresses the logs now.")],
    "search": [("Find a file by name", "where is my file, dove ho messo il file, locate a file", "`find / -name 'NAME*'` searches every directory for names that start with NAME."),
               ("Find text inside files", "which file contains this word, quale file contiene, search text", "`grep -rn WORD DIR` prints every file and line under DIR that holds WORD."),
               ("Find recently changed files", "what did I change today, file modificati di recente, newest files", "`find DIR -mtime -1` lists the files under DIR changed in the last day.")],
}


def g_sibling(rng, n_prompts=8):
    out, sid = [], 0
    for fam, secs in HELP.items():
        texts = [f"[manual: {t}] Asked as: {a}\n{b}" for t, a, b in secs]
        others = [f"[manual: {t}] Asked as: {a}\n{b}" for f2, s2 in HELP.items() if f2 != fam for t, a, b in s2]
        for i, (t, a, b) in enumerate(secs):
            for _ in range(n_prompts):
                neg = [x for k, x in enumerate(texts) if k != i] + [rng.choice(others)]
                out.append(item("sibling", 10000 + sid, texts[i], neg,
                                f"how to do this on the computer: {t.lower()} (the help section says: {b})", f"sib:{t}"))
            sid += 1
    return out


RAW = [  # (note, what to ask, a record sharing the topic word)
    ("[said] non reggo il peperoncino, mi fa stare male", "whether there is a spicy ingredient the user avoids", "[fact] food: mi piace la cucina messicana"),
    ("[said] la notte dormo con la finestra aperta anche d'inverno", "whether the user likes a cold bedroom at night", "[fact] heating: il riscaldamento si accende alle 6"),
    ("[said] il martedi' porto mia figlia a nuoto", "who the user takes to the swimming pool, and when", "[fact] gym: la palestra chiude alle 22"),
    ("[said] odio le riunioni prima delle nove", "at what time the user does not want meetings", "[fact] calendar: le riunioni del team sono in sala blu"),
    ("[said] il caffe' lo bevo solo amaro", "whether the user puts sugar in coffee", "[fact] coffee_machine: la macchina del caffe' e' una Bialetti"),
    ("[said] ho paura dell'aereo, se posso prendo il treno", "how the user prefers to travel long distances", "[fact] airport: l'aeroporto piu' vicino e' a 40 minuti"),
    ("[said] porto le lenti a contatto, non gli occhiali", "whether the user wears glasses", "[fact] optician: l'ottico e' in piazza"),
    ("[said] la sera leggo sempre un'ora prima di dormire", "what the user does before going to sleep", "[fact] library: la biblioteca apre alle 9"),
    ("[said] sono mancino, il mouse lo uso con la sinistra", "which hand the user writes with", "[fact] mouse: il mouse e' wireless"),
    ("[said] in vacanza preferisco la montagna al mare", "where the user likes to go on holiday", "[fact] beach: la spiaggia piu' vicina e' a un'ora"),
    ("[said] il mio orologio e' sempre avanti di dieci minuti", "whether the time on the user's watch can be trusted", "[fact] watch: l'orologio l'ho comprato a Natale"),
    ("[said] dopo le sei di sera niente caffeina", "whether the user can have an espresso after dinner", "[fact] bar: il bar sotto casa fa un buon cappuccino"),
    ("[said] mi si gela il naso solo a pensare allo sci", "whether the user enjoys winter sports", "[fact] skis: gli sci sono in cantina"),
    ("[said] ho smesso di fumare a marzo", "whether the user still smokes", "[fact] balcony: sul balcone ci sono due sedie"),
    ("[said] le piante in salotto le annaffio la domenica", "when the user waters the plants", "[fact] living_room: il salotto ha due finestre"),
    ("[said] parlo bene il tedesco, ho vissuto due anni a Vienna", "which foreign languages the user speaks", "[fact] course: il corso serale e' il mercoledi'"),
    ("[said] con la bici vado al lavoro solo se non piove", "how the user gets to work when the weather is good", "[fact] office: l'ufficio e' al terzo piano"),
    ("[said] la lavastoviglie la faccio partire di notte perche' costa meno", "when it is cheaper for the user to run appliances", "[fact] kitchen: la cucina e' a gas"),
    ("[said] in macchina ascolto solo podcast di storia", "what the user listens to while driving", "[fact] radio: l'autoradio ha il bluetooth"),
    ("[said] I can't stand horror films, they keep me awake", "what kind of film to avoid picking for the user", "[fact] cinema: the cinema on the corner has cheap tickets on Monday"),
    ("[said] my knees hurt if I run on asphalt, I stick to the park trails", "where the user prefers to go running", "[fact] shoes: running shoes bought in spring"),
    ("[said] I get seasick even on short ferry rides", "whether a boat trip is a good idea for the user", "[fact] harbour: the harbour car park is free on Sundays"),
    ("[said] the downstairs neighbour complains if I do laundry after ten", "until what time the user can run the washing machine", "[fact] laundry: detergent is under the sink"),
    ("[said] I only answer work email in the morning, never after lunch", "when the user deals with work email", "[fact] email_client: the mail app is set to dark mode"),
    ("[said] I'd rather walk twenty minutes than take a crowded bus", "how the user prefers to get around town", "[fact] bus: the bus pass renews in September"),
    ("[said] whenever I travel I bring my own pillow", "what the user always packs for a trip", "[fact] suitcase: the big suitcase is in the attic"),
    ("[said] I write everything in pencil because I change my mind a lot", "what the user prefers to write with", "[fact] stationery: the printer paper is in the second drawer"),
    ("[said] my grandmother's ring is in the blue box in the wardrobe", "where a family heirloom is kept", "[fact] wardrobe: the wardrobe door sticks"),
    ("[said] cilantro tastes like soap to me", "whether a herb should be left out of the user's food", "[fact] herbs: basil and mint grow on the windowsill"),
    ("[said] I'm terrible with names, I write them on the back of business cards", "how the user remembers people's names", "[fact] cards: business cards printed last year"),
    ("[said] quando guido di notte vedo male, evito l'autostrada", "whether the user likes driving at night", "[fact] car_lights: i fari sono stati cambiati"),
    ("[said] il pane lo compro solo dal forno vicino alla stazione", "where the user buys bread", "[fact] station: la stazione ha un parcheggio a pagamento"),
    ("[said] se fa piu' di trenta gradi non esco prima del tramonto", "whether the user goes out on very hot afternoons", "[fact] air_conditioner: il condizionatore e' in camera"),
    ("[said] il sabato mattina chiamo mia madre, sempre", "what the user does every Saturday morning", "[fact] phone_plan: il piano telefonico ha 100 giga"),
    ("[said] ho il terrore dei ragni, in cantina ci va mio fratello", "who goes down to the cellar and why", "[fact] cellar: la cantina ha la luce rotta"),
    ("[said] mi addormento solo con il rumore della pioggia in sottofondo", "what helps the user fall asleep", "[fact] speaker: la cassa bluetooth e' in salotto"),
]


def g_raw(rng, n_prompts=4):
    out = []
    for i, (note, ask, near) in enumerate(RAW):
        for _ in range(n_prompts):
            others = [RAW[(i + k) % len(RAW)][0] for k in (1, 2, 3, 5, 7)]
            neg = [near] + rng.sample(others, 2)
            out.append(item("raw", 20000 + i, note, neg, ask + " (the user mentioned it in passing, in other words)",
                            f"raw{i}"))
    return out


def g_owner(p, rng):
    out = []
    (d, m), ((pit, pen), pn) = p.bday, p.pet
    user_b = fact(rng, "birthday", f"il mio compleanno e' il {d} {m[0]}", f"my birthday is {m[1]} {d}")
    user_j = fact(rng, "job", f"lavoro come {p.job[0]}", f"I work as a {p.job[1]}")
    user_c = fact(rng, "home_city", f"vivo a {p.city}", f"I live in {p.city}")
    a, b, c = rng.sample(p.rels, 3)
    R = lambda r: [r["words"]]

    def rb(r):
        return fact(rng, f"{r['key']}_birthday", f"il compleanno {di(r['it'])} e' il {r['bday'][0]} {r['bday'][1][0]}",
                    f"{possessive(r['en'])} birthday is on {r['bday'][1][1]} {r['bday'][0]}")

    def rj(r):
        return fact(rng, f"{r['key']}_job", f"{r['it']} lavora come {r['job'][0]}", f"{r['en']} works as a {r['job'][1]}")

    def rc(r):
        return fact(rng, f"{r['key']}_city", f"{r['it']} vive a {r['city']}", f"{r['en']} lives in {r['city']}")

    def rp(r):
        return fact(rng, f"{r['key']}_phone", f"{r['it']} ha un {r['phone']}", f"{r['en']} has a {r['phone']}")
    for r, o in ((a, b), (b, c)):
        out.append(item("owner", p, rb(r), [user_b, rb(o), rj(r)], f"when {possessive(r['en'])} birthday is", "owner:bday",
                        must=R(r), avoid=[r["bday"][1][0], r["bday"][1][1]]))
        out.append(item("owner", p, rj(r), [user_j, rj(o), rb(r)], f"what {r['en']} does for a living", "owner:job",
                        must=R(r), avoid=list(r["job"])))
        out.append(item("owner", p, rc(r), [user_c, rc(o), rj(r)], f"where {r['en']} lives", "owner:city",
                        must=R(r), avoid=[r["city"]]))
    out.append(item("owner", p, rp(a), [rp(b), rp(c), rj(a)], f"which phone {r['en']} has".replace(r["en"], a["en"]),
                    "owner:phone", must=R(a), avoid=[a["phone"]]))
    out.append(item("owner", p, user_b, [rb(a), rb(b), user_j], "when the user's OWN birthday is (not a relative's)",
                    "owner:self_bday", avoid=[m[0], m[1]]))
    out.append(item("owner", p, user_j, [rj(a), rj(b), user_b], "what the user's OWN job is (not a relative's)",
                    "owner:self_job", avoid=list(p.job)))
    mine = rng.choice((f"[fact] pet: il mio {pit} si chiama {pn}", f"[said] my {pen} is called {pn}"))
    other_pn = rng.choice([x for x in PETNAMES if x != pn])
    theirs = rng.choice((f"[fact] {a['key']}_pet: il {pit} {di(a['it'])} si chiama {other_pn}",
                         f"[said] {possessive(a['en'])} {pen} is called {other_pn}"))
    out.append(item("owner", p, mine, [theirs, user_b, rj(a)], f"the name of the user's own {pen}", "owner:self_pet", avoid=[pn]))
    out.append(item("owner", p, theirs, [mine, rj(a), rb(a)], f"the name of {possessive(a['en'])} {pen}", "owner:pet",
                    must=R(a), avoid=[other_pn]))
    return out


def g_table(p, rng):
    out = []
    d = rng.choice(DIRS)
    kind = rng.choice(("clients", "contacts", "inventory", "expenses"))
    people = rng.sample(NAMES_F + NAMES_M, 4)
    if kind == "clients":
        path, head = f"{d}/clienti.csv", "nome,citta,piano,scadenza"
        rows = [f"{n} {rng.choice(SURNAMES)},{rng.choice(CITIES)},{rng.choice(('base', 'pro', 'famiglia'))},{rng.randint(1, 28)}/{rng.randint(1, 12)}" for n in people]
        asks = [(f"which plan {n} has in the customers table", n) for n in people] + [(f"when {n}'s plan expires", n) for n in people[:2]]
    elif kind == "contacts":
        path, head = f"{d}/contacts.csv", "name,phone,city,birthday"
        rows = [f"{n} {rng.choice(SURNAMES)},+39 3{rng.randint(10, 99)} {rng.randint(1000000, 9999999)},{rng.choice(CITIES)},{rng.randint(1, 28)}/{rng.randint(1, 12)}" for n in people]
        asks = [(f"{n}'s phone number from the contacts file", n) for n in people] + [(f"which city {n} is from, per the contacts list", n) for n in people[:2]]
    elif kind == "inventory":
        path, head = f"{d}/magazzino.csv", "articolo,quantita,scaffale"
        items_ = rng.sample(("viti", "lampadine", "batterie AA", "nastro adesivo", "colla", "cavi HDMI", "guanti"), 4)
        people = items_
        rows = [f"{x},{rng.randint(0, 80)},{rng.choice('ABCD')}{rng.randint(1, 9)}" for x in items_]
        asks = [(f"how many {x} are left in the storeroom table", x) for x in items_]
    else:
        path, head = f"{d}/spese.csv", "data,voce,euro"
        items_ = rng.sample(("affitto", "spesa", "benzina", "dentista", "regali", "palestra", "treno"), 4)
        people = items_
        rows = [f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d},{x},{rng.randint(10, 400)}.{rng.randint(0, 99):02d}" for x in items_]
        asks = [(f"how much the user spent on {x}, according to the expenses table", x) for x in items_]
    chunks = [f"[{path}] {head}\n{r}" for r in rows]
    ran = f"{p.episode()} The agent ran a count over {path} and printed the totals."
    for j, (ask, key) in enumerate(asks):
        i = people.index(key)
        neg = [c for k, c in enumerate(chunks) if k != i][:2] + [ran]
        out.append(item("table", p, chunks[i], neg, ask, f"table:{kind}", must=[[key, key.lower()]]))
    code = f"[{d}/conta.py] import csv\nrows = list(csv.reader(open('{path}')))[1:]\nby = {{}}\nfor r in rows:\n    by[r[2]] = by.get(r[2], 0) + 1\nprint(by)"
    ran2 = f"{p.episode()} The agent ran {d}/conta.py and showed the result."
    out.append(item("table", p, code, [ran2, chunks[0], ran], f"what the script conta.py groups or counts by", "table:code",
                    must=[["conta.py", "conta"]]))
    return out


def g_temporal(p, rng):
    out = []
    c_old, c_new = rng.sample(CARS, 2)
    ph_old, ph_new = rng.sample(PHONES, 2)
    g = rng.choice(HOBBIES)
    da, db = rng.sample(DAYS, 2)
    i_old, i_new = rng.sample(ISPS, 2)
    ct_old, ct_new = rng.sample(CITIES, 2)
    pairs = [
        ("car", f"[fact] car: {c_old}", rng.choice((f"[said] ho venduto la {c_old.split()[1]}, adesso guido una {c_new}",
                                                     f"{p.episode()} The user said they sold the {c_old} and now drive a {c_new}.")),
         "which car the user drives now", [c_old, c_new]),
        ("phone", f"[fact] phone: {ph_old}", rng.choice((f"{p.episode()} The user said they switched to a {ph_new} last week.",
                                                         f"[said] ho cambiato telefono, ora ho un {ph_new}")),
         "which phone the user has now", [ph_new]),
        ("class", f"[said] il corso di {g[0]} e' il {da[0]}", rng.choice((f"[said] ho spostato il corso di {g[0]} al {db[0]}",
                                                                          f"[said] the {g[1]} class moved to {db[1]}")),
         f"which day the user's {g[1]} class is on now", [db[0], db[1]]),
        ("isp", f"[fact] isp: {i_old}", rng.choice((f"[said] sono passato a {i_new}, la fibra e' piu' veloce",
                                                    f"{p.episode()} The user said they changed internet provider to {i_new}.")),
         "who the user's internet provider is now", [i_new]),
        ("home", f"[fact] home_city: vivo a {ct_old}", rng.choice((f"[said] mi sono trasferito a {ct_new} il mese scorso",
                                                                   f"[said] I moved to {ct_new} last month")),
         "which city the user lives in now", [ct_new]),
    ]
    for key, old, new, ask, avoid in rng.sample(pairs, 4):
        neg = [old] + rng.sample(generic(p, rng), 2)
        out.append(item("temporal", p, new, neg, ask + " (it changed recently)", f"temporal:{key}", avoid=avoid))
    return out


def g_contra(p, rng):
    out = []
    h1, h2 = rng.sample(range(6, 22), 2)
    d1, d2 = rng.sample(DAYS, 2)
    r = rng.choice(p.rels)
    m = rng.choice(MONTHS)
    city = rng.choice(CITIES)
    r1, r2 = rng.sample(range(2, 30), 2)
    pairs = [
        ("train", f"{p.episode()} The user said the train to {city} leaves at {h1}:15.",
         rng.choice((f"[said] mi ero sbagliato, il treno per {city} parte alle {h2}:40", f"[said] correction, the {city} train is at {h2}:40")),
         f"what time the user's train to {city} leaves", [f"{h2}:40", f"{h1}:15"]),
        ("dinner", f"[said] la cena {da(r['it'])} e' {d1[0]}", f"[said] correzione: la cena {da(r['it'])} e' {d2[0]}, non {d1[0]}",
         f"which day the dinner at {possessive(r['en'])} place is", [d2[0], d2[1]]),
        ("bday", f"[fact] {r['key']}_birthday: il compleanno {di(r['it'])} e' il {h1} {m[0]}",
         rng.choice((f"[said] mi sbagliavo, il compleanno {di(r['it'])} e' il {h2} {m[0]}", f"[said] I got it wrong, {possessive(r['en'])} birthday is the {h2}th of {m[1]}")),
         f"the date of {possessive(r['en'])} birthday", [m[0], m[1]]),
        ("room", f"[said] la riunione del lunedi' e' in sala {r1}", f"[said] hanno spostato la riunione del lunedi' in sala {r2}",
         "which room the Monday meeting is in", [str(r2)]),
        ("delivery", f"[said] the courier said the parcel arrives on {d1[1]}", f"[said] new message from the courier: the parcel comes {d2[1]} instead",
         "when the parcel is going to arrive", [d2[1], d1[1]]),
    ]
    for key, old, new, ask, avoid in rng.sample(pairs, 3):
        neg = [old] + rng.sample(generic(p, rng), 2)
        must = [r["words"]] if key in ("dinner", "bday") else []
        out.append(item("contradiction", p, new, neg, ask + " (an earlier record was corrected)", f"contra:{key}",
                        must=must, avoid=avoid))
    return out


def g_multihop(p, rng):
    out = []
    for r in rng.sample(p.rels, 3):
        df = rng.choice((f"[fact] {r['key']}: {r['it']} si chiama {r['name']}", f"[said] {r['en']} is called {r['name']}"))
        moved = rng.choice((f"[said] {r['name']} si e' trasferit{'a' if r['sex'] == 'f' else 'o'} a {r['city']}",
                            f"[said] {r['name']} moved to {r['city']}"))
        job = rng.choice((f"[said] {r['name']} fa il lavoro di {r['job'][0]}", f"[said] {r['name']} works as a {r['job'][1]}"))
        others = [f"[fact] {x['key']}: {x['it']} si chiama {x['name']}" for x in p.rels if x is not r][:2]
        what = rng.choice((("where", f"where {r['en']} lives now", moved, [r["city"]]),
                           ("job", f"what {r['en']} does for a living", job, list(r["job"]))))
        out.append(item("multihop", p, df, others + [rng.choice(generic(p, rng))], what[1], "hop1", must=[r["words"]],
                        avoid=what[3]))
        out.append(item("multihop", p, what[2], [df, job if what[0] == "where" else moved, others[0]], what[1], "hop2",
                        must=[r["words"]], avoid=what[3], suffix=r["name"]))
    return out


PER_PERSONA = {"para": g_para, "exact": g_exact, "pointer": g_pointer, "hub": g_hub, "owner": g_owner,
               "table": g_table, "temporal": g_temporal, "contradiction": g_contra, "multihop": g_multihop}
ITEM_CAP = 600
CLASSES = ("para", "exact", "pointer", "sibling", "hub", "owner", "raw", "table", "temporal", "contradiction", "multihop")


def items_main(out, seed=7, n_personas=120):
    rng = random.Random(seed)
    its = []
    for pid in range(n_personas):
        p = Persona(rng, pid)
        for cls, g in PER_PERSONA.items():
            its += g(p, rng)
    its += g_sibling(rng) + g_raw(rng)
    by_cls = {}
    for x in its:
        by_cls.setdefault(x["cls"], []).append(x)
    # at most ITEM_CAP items per class (whole classes are capped again in build): spares model time where the
    # generators make more items than the class can keep
    its = [x for c in CLASSES for x in (rng.sample(by_cls[c], ITEM_CAP) if len(by_cls[c]) > ITEM_CAP else by_cls[c])]
    for i, x in enumerate(its):
        x["id"] = i
    with open(out, "w") as f:
        for x in its:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    notes = sorted({note_key(t) for x in its for t in [x["pos"]] + x["neg"] if REWRITABLE.match(t)})
    with open(os.path.join(os.path.dirname(out) or ".", "notes.jsonl"), "w") as f:
        for t in notes:
            f.write(json.dumps({"text": t, "keep": keep_tokens(t)}, ensure_ascii=False) + "\n")
    by = {}
    for x in its:
        by[x["cls"]] = by.get(x["cls"], 0) + 1
    print(json.dumps({"items": len(its), "notes": len(notes), "per_class": by}))


REWRITABLE = re.compile(r"^\[(fact|said)\] ")  # the user's records; episodes are the agent's log lines, kept as written
EPNUM = re.compile(r"^\[episode (\d+)\] ")


def note_key(t):
    """A record text with its episode number masked: one rewrite serves every episode of the same wording."""
    return EPNUM.sub("[episode #] ", t)


def swap_text(t, RW):
    """t, or its rewrite when there is one, for half of the texts (a hash of t decides, the same in every record)."""
    k = note_key(t)
    if k not in RW or not int(hashlib.md5(t.encode()).hexdigest(), 16) % 2:
        return t
    m = EPNUM.match(t)
    return RW[k].replace("[episode #]", f"[episode {m.group(1)}]", 1) if m else RW[k]


def keep_tokens(t):
    """What a rewrite of t must keep, as groups of alternatives (one of each group must appear): numbers, names,
    identifiers and paths, months and days (either language), and the person it is about (any word for them)."""
    body = REWRITABLE.sub("", t)
    if t.startswith("[fact] "):
        body = body.split(": ", 1)[-1]
    toks = re.findall(r"/[\w./-]+\w|[\w./:+-]*\d[\w./:+-]*|\b[A-Z][\w+-]+|[\w-]+\.(?:sh|py|txt|md|csv)", body)
    G = [[x] for x in sorted({x.strip(".,:") for x in toks if len(x.strip(".,:")) > 1} - {"The", "I", "Il", "La", "Tool"})]
    low = " " + body.lower() + " "
    for pairs in (MONTHS, DAYS):
        G += [[a.rstrip("'"), b.lower()] for a, b in pairs if f" {a.rstrip(chr(39))}" in low or f" {b.lower()}" in low]
    for it, en, key, sex, ws in RELS:
        if it in low or en in low or any(f" {w} " in low for w in ws.split()):
            G.append(ws.split() + [it, en])
    return G


# ---- stage 3: build ----

FILLERS = re.compile(r"\b(um+|uh+|uhm|ehm+|erm|hmm+|mmm+|no wait|anzi|i mean|cioe')\b", re.I)


def style_rejects(q):
    """Why q is not allowed in training (the registers kept for the style-shift set), or None."""
    if FILLERS.search(q):
        return "spoken"
    if re.search(r"[.!?]\s+\S", q):
        return "multi_sentence"
    return None


IT_W = set("il lo la le gli di che cosa come quando dove quale qual mio mia miei mie sono ho ha e' è per con non mi ti un una "
           "del della dei perche perché quanto quanti quanta dimmi ricordi sai fammi vado faccio chi c'e' ce".split())
EN_W = set("the my is are what when where which how do does did i me you of to a an for can could please tell about have "
           "has was who show find check i'm whats what's".split())
META = re.compile(r"\b(spelling|grammar|typo|mistake|search box|keywords?|non-native|errore di battitura|scritto in fretta)\b", re.I)
YOUR = re.compile(r"\b(what do you do|do you work|are you from|your|yours|tuo|tua|tuoi|tue)\b(?!\s+(memory|memoria|notes?|note|records?|files?|list|data|archive|archivio))", re.I)


def lang_of(q, label):
    """it or en by function words; the slot's label breaks a tie."""
    w = re.findall(r"[\w'èé]+", q.lower())
    i, e = sum(x in IT_W for x in w), sum(x in EN_W for x in w)
    return "it" if i > e else "en" if e > i else label


TYPO = "qwertyuiopasdfghjklzxcvbnm"


FIRST = re.compile(r"\b(i|i'm|my|me|mine|io|mio|mia|miei|mie|mi|lavoro|vivo|sono|ho|faccio|vado)\b", re.I)
THIRD = re.compile(r"\b(he|she|his|her|him|lui|lei|suo|sua|lavora|vive|abita|works|lives)\b", re.I)


def rels_in(t):
    low = " " + t.lower() + " "
    return {key for it, en, key, _, ws in RELS if it in low or en in low or any(f" {w} " in low for w in ws.split())}


def rewrite_ok(orig, rw):
    """A record rewrite keeps whose record it is: no new person, the user's own record stays first person, and it
    does not balloon (a cut-off generation)."""
    if rels_in(rw) - rels_in(orig) or len(rw) > 2.2 * len(orig) + 20:
        return False
    body = lambda t: t.split("] ", 1)[-1].split(": ", 1)[-1] if t.startswith("[fact]") else t.split("] ", 1)[-1]
    if not rels_in(orig) and FIRST.search(body(orig)) and (not FIRST.search(body(rw)) or THIRD.search(body(rw))):
        return False
    return True


def noisy(q, rng):
    """Rule noise on a message: one typo, lowercase, no final punctuation, a doubled letter (one of them)."""
    w = q.split()
    k = rng.randrange(4)
    if k == 0 and w:
        i = rng.randrange(len(w))
        x = w[i]
        if len(x) > 3 and x.isalpha():
            j = rng.randrange(1, len(x) - 1)
            x = rng.choice((x[:j] + x[j + 1:], x[:j] + x[j + 1] + x[j] + x[j + 2:], x[:j] + x[j] + x[j:]))
            w[i] = x
        return " ".join(w)
    if k == 1:
        return q.lower()
    if k == 2:
        return q.rstrip("?.!")
    return q.lower().rstrip("?.!")


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def ok_query(q, it):
    """None if q fits item it, else the reason."""
    lq = q.lower()
    if not 2 <= len(q) <= 220 or "\n" in q:
        return "length"
    for g in it["must"]:
        if not any(x.lower() in lq for x in g):
            return "must"
    for a in it["avoid"]:
        if len(a) > 2 and re.search(r"(?<!\w)" + re.escape(a.lower()) + r"(?!\w)", lq):
            return "answer_in_query"
    if it["short"] and len(q.split()) > 5:
        return "not_short"
    if META.search(q):
        return "meta"
    if YOUR.search(q):
        return "second_person"
    return style_rejects(q)


def minhash_dups(texts, k=4, perms=64, bands=16, thr=0.8):
    """Indices of near-duplicates (char k-shingle Jaccard >= thr against an earlier text), MinHash + LSH."""
    rows = perms // bands
    seeds = [hashlib.md5(str(i).encode()).digest()[:8] for i in range(perms)]
    sh = [{norm(t)[i:i + k] for i in range(max(1, len(norm(t)) - k + 1))} for t in texts]
    sig = []
    for s in sh:
        hs = [int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little") for x in s]
        sig.append([min(h ^ int.from_bytes(sd, "little") for h in hs) for sd in seeds])
    buckets, dup = {}, set()
    for i, sg in enumerate(sig):
        cands = set()
        for b in range(bands):
            key = (b, tuple(sg[b * rows:(b + 1) * rows]))
            cands |= set(buckets.get(key, []))
            buckets.setdefault(key, []).append(i)
        for j in cands:
            if j not in dup and len(sh[i] & sh[j]) / max(1, len(sh[i] | sh[j])) >= thr:
                dup.add(i)
                break
    return dup


def build(items_path, para_dir, out_dir, seed=7, cap_share=0.03, max_per_item=3, class_cap=1000):
    import quality as QL
    rng = random.Random(seed)
    its = [json.loads(l) for l in open(items_path)]
    P = {}
    for l in open(os.path.join(para_dir, "asks.jsonl")):
        x = json.loads(l)
        P.setdefault(x["id"], []).extend(x["msgs"])
    J = {}
    jp = os.path.join(para_dir, "judge.jsonl")
    if os.path.exists(jp):
        for l in open(jp):
            x = json.loads(l)
            J[x["id"]] = x["ok"]
    RW = {}
    for l in open(os.path.join(para_dir, "notes_out.jsonl")):
        x = json.loads(l)
        if x.get("rewrite") and rewrite_ok(x["text"], x["rewrite"]):
            RW[x["text"]] = x["rewrite"]
    swap = lambda t: swap_text(t, RW)
    ev = CD.EvalSide(style_shift=True)
    counts = {"candidates": 0, "rejected": {}, "leak": {}, "exact_dup": 0, "near_dup": 0, "template_cap": 0,
              "item_cap": 0, "class_cap": 0, "rewrites_available": len(RW)}
    rej = lambda why: counts["rejected"].__setitem__(why, counts["rejected"].get(why, 0) + 1)
    cand = []
    for it in its:
        ms = P.get(it["id"], [])
        jv = J.get(it["id"], [True] * len(ms))
        counts["judge_no"] = counts.get("judge_no", 0) + sum(not v for v in jv[:len(ms)])
        qs = [(m["q"], lang_of(m["q"], m["lang"]), m["style"], "llm") for m, v in zip(ms, jv) if v]
        qs += [(s, lang_of(s, "en"), "seed", "rule") for s in it["seeds"]]
        extra = [(noisy(q, rng), lg, st + "+noise", "rule") for q, lg, st, src in qs if src == "llm" and rng.random() < 0.15]
        for q, lg, st, src in qs + extra:
            q = re.sub(r"\s+", " ", q.strip().strip('"').strip())
            counts["candidates"] += 1
            why = ok_query(q, it)
            if why:
                rej(why)
                continue
            if it["suffix"]:
                q = f"{q} {it['suffix']}"
            pos, neg = swap(it["pos"]), [swap(n) for n in it["neg"]]
            if pos in neg:
                rej("pos_in_neg")
                continue
            x = {"cls": it["cls"], "lang": lg, "q": q, "pos": pos, "neg": neg, "persona": it["persona"], "tpl": it["tpl"],
                 "item": it["id"], "style": st, "src": src}
            why = ev.leak(x)
            if why:
                counts["leak"][why] = counts["leak"].get(why, 0) + 1
                continue
            cand.append(x)
    seen, uniq = set(), []
    for x in cand:
        k = (norm(x["q"]), x["pos"])
        if k in seen:
            counts["exact_dup"] += 1
            continue
        seen.add(k)
        uniq.append(x)
    by_pos = {}
    for i, x in enumerate(uniq):
        by_pos.setdefault(x["pos"], []).append(i)
    drop = set()
    for idx in by_pos.values():  # near-duplicate messages for the same positive
        d = minhash_dups([uniq[i]["q"] for i in idx])
        drop |= {idx[j] for j in d}
    counts["near_dup"] = len(drop)
    uniq = [x for i, x in enumerate(uniq) if i not in drop]
    rng.shuffle(uniq)
    # cap per item, per class, then the template cap: no skeleton and no 3-word prefix above cap_share
    per_item, per_cls, kept = {}, {}, []
    for x in sorted(uniq, key=lambda x: (x["src"] != "llm", rng.random())):
        if per_item.get(x["item"], 0) >= max_per_item:
            counts["item_cap"] += 1
            continue
        per_item[x["item"]] = per_item.get(x["item"], 0) + 1
        kept.append(x)
    rng.shuffle(kept)
    kept2 = []
    for x in kept:
        if per_cls.get(x["cls"], 0) >= class_cap:
            counts["class_cap"] += 1
            continue
        per_cls[x["cls"]] = per_cls.get(x["cls"], 0) + 1
        kept2.append(x)
    final = QL.cap_templates(kept2, cap_share, counts)
    os.makedirs(out_dir, exist_ok=True)
    dev_of = lambda x: (x["persona"] % 10 == 9) if x["persona"] < 10000 else (x["tpl"] in DEV_TPL)
    stats = {"seed": seed, "items": len(its), "counts": counts, "classes": {}}
    with open(f"{out_dir}/train.jsonl", "w") as tr, open(f"{out_dir}/dev.jsonl", "w") as dv:
        for x in final:
            (dv if dev_of(x) else tr).write(json.dumps(x, ensure_ascii=False) + "\n")
    for c in CLASSES:
        xs = [x for x in final if x["cls"] == c]
        stats["classes"][c] = {"train": sum(not dev_of(x) for x in xs), "dev": sum(dev_of(x) for x in xs),
                               "it": sum(x["lang"] == "it" for x in xs), "en": sum(x["lang"] == "en" for x in xs),
                               "llm": sum(x["src"] == "llm" for x in xs)}
    for f in ("train.jsonl", "dev.jsonl"):
        stats[f] = {"bytes": os.path.getsize(f"{out_dir}/{f}"),
                    "sha256": hashlib.sha256(open(f"{out_dir}/{f}", "rb").read()).hexdigest()}
    json.dump(stats, open(f"{out_dir}/stats.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "classes"}, indent=1))
    for c, v in stats["classes"].items():
        print(c, v)


# dev for the shared items (help sections, raw notes): whole sections and notes
DEV_TPL = {f"sib:{t}" for i, (t, _, _) in enumerate(s for f in HELP.values() for s in f) if i % 7 == 3} | \
          {f"raw{i}" for i in range(len(RAW)) if i % 7 == 3}


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    if "--seed" in a:
        kw["seed"] = int(a.pop(a.index("--seed") + 1)); a.remove("--seed")
    if a[0] == "items":
        if "--personas" in a:
            kw["n_personas"] = int(a.pop(a.index("--personas") + 1)); a.remove("--personas")
        items_main(a[1], **kw)
    elif a[0] == "build":
        build(a[1], a[2], a[3], **kw)
    else:
        sys.exit(__doc__)
