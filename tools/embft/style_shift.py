#!/usr/bin/env python3
"""T75: the STYLE-SHIFT test set. Written by hand over the T69 corpus (tools/memeval.py), never trained on.

  style_shift.py            check the gold keys against the corpus and print the counts
  style_shift.py --json F   write the set as JSON (the schema of memeval.queries(), every row split held-out)

It asks the T69 kinds of questions in two registers that the training generator never writes (gen_data.py rejects
both, see `style_rejects`):
  spoken   a message dictated through speech-to-text: lowercase, no punctuation, fillers (um, uh, ehm, allora),
           self-corrections ("no wait", "anzi")
  buried   the question comes after two or more sentences about the user's situation
If the fine-tune only matches the training data's style, its gain on T69 does not carry over to this set.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

M, MAN, F = "memory", "manual", "files"
SP, BU = "spoken", "buried"
# (query, style, lang, pool, class, gold keys, need keys); several keys separated by ";"
SET = [
    # spoken, English
    ("so um the slash home drive how much space did it have left last time you checked", SP, "en", M, "para", "m4", ""),
    ("uh what processor is in this box again", SP, "en", M, "para", "m23", ""),
    ("ok so when's the um the weekly call with acme", SP, "en", M, "para", "m12", ""),
    ("um remind me how the backups work like where do they go", SP, "en", M, "para", "m22", ""),
    ("where did i put the uh the wifi password no wait not put where is it saved", SP, "en", M, "para", "m35", ""),
    ("what's the uh the router model i've got at home", SP, "en", M, "para", "m47", ""),
    ("which text editor am i using these days um and with what theme", SP, "en", M, "para", "m26", ""),
    ("uh how do i like freeze everything to disk so i can turn it off and come back later", SP, "en", MAN, "para", "man:Hibernation", ""),
    ("um so if i've got a python file how do i run it on here", SP, "en", MAN, "para", "man:Running Python", ""),
    ("where can i see the uh the kernel messages the boot log thing", SP, "en", MAN, "para", "man:Kernel log", ""),
    ("so um what's on the shopping list", SP, "en", F, "para", "f:/notes/spesa.txt", ""),
    ("uh how do i make the carbonara again like what goes in it", SP, "en", F, "para", "f:/home/ricetta_carbonara.txt", ""),
    ("um what's this computer called on the network", SP, "en", F, "para", "f:/etc/hostname", ""),
    ("uh what phone does my brother have", SP, "en", M, "owner", "m106", ""),
    ("um what kind of laptop is my sister on", SP, "en", M, "owner", "m110", ""),
    ("what's my cat's name again um i blanked", SP, "en", M, "owner", "m11", ""),
    ("who's uh my dad's doctor", SP, "en", M, "owner", "m109", ""),
    ("uh which herb do i never want in my food", SP, "en", M, "raw", "m124", ""),
    ("if i get locked out um who has the spare keys", SP, "en", M, "raw", "m130", ""),
    ("um am i allergic to any like antibiotics", SP, "en", M, "raw", "m128", ""),
    ("uh what size shoes do i wear", SP, "en", M, "raw", "m134", ""),
    ("um what phone am i on right now i switched didn't i", SP, "en", M, "temporal", "m56", ""),
    ("uh what do i drive at the moment", SP, "en", M, "temporal", "m58", ""),
    ("how much is the rent gonna be um after the increase", SP, "en", M, "temporal", "m71", ""),
    ("when's piano now um did it move", SP, "en", M, "temporal", "m73", ""),
    ("uh what email should people use for me now", SP, "en", M, "temporal", "m75", ""),
    ("so did the backup on the twentieth actually go through or not", SP, "en", M, "contradiction", "m77", ""),
    ("um what time's the friday train to milano i keep forgetting", SP, "en", M, "contradiction", "m83", ""),
    ("uh when do i have to bring the library book back", SP, "en", M, "contradiction", "m91", ""),
    ("um when is marta getting here tonight", SP, "en", M, "contradiction", "m89", ""),
    ("um where's my best friend living these days", SP, "en", M, "multihop", "m94", "m93"),
    ("when does my sister's dog need its uh its shot", SP, "en", M, "multihop", "m99", "m40"),
    ("uh what's my girlfriend's job", SP, "en", M, "multihop", "m101", "m25"),
    ("um how much did the electricity bill come to this month", SP, "en", F, "table", "f:/home/spese_novembre.csv", ""),
    ("um how old is sara gallo in that people list", SP, "en", F, "table", "f:/demo/people.csv", ""),
    ("uh when do i fly back from japan", SP, "en", F, "pointer", "f:/home/viaggio_giappone.md", ""),
    ("um the office printer what ip address does it have", SP, "en", F, "pointer", "f:/home/stampante.txt", ""),
    ("uh what's my name do you know it", SP, "en", M, "hub", "m0", ""),
    ("um which language am i studying", SP, "en", M, "hub", "m36", ""),
    ("uh the brother hl l2350dw what's that one", SP, "en", M, "exact", "m18;f:/home/stampante.txt", ""),
    ("um what's my passport number", SP, "en", M, "noanswer", "", ""),
    ("uh what did the doctor say about my knee", SP, "en", M, "noanswer", "", ""),
    # spoken, Italian
    ("allora ehm entro quando devo pagare la luce", SP, "it", M, "para", "m7", ""),
    ("ehm che giorni vado in palestra", SP, "it", M, "para", "m29", ""),
    ("ehm ho sbagliato a scrivere come rifaccio il turno di prima", SP, "it", MAN, "sibling", "man:Undo and redo a turn", ""),
    ("ehm mia madre in che citta' sta", SP, "it", M, "owner", "m112", ""),
    ("allora che internet ho adesso a casa ehm che operatore", SP, "it", M, "temporal", "m63", ""),
    ("ehm quando la vedo mia sorella alla fine sabato o domenica", SP, "it", M, "contradiction", "m81", ""),
    ("ehm a che ora vado a dormire di solito", SP, "it", M, "raw", "m125", ""),
    ("ehm quanti nipoti ho da parte di mia sorella", SP, "it", M, "multihop", "m102", "m92"),
    ("ehm quanto ho speso di benzina a novembre", SP, "it", F, "table", "f:/home/spese_novembre.csv", ""),
    ("ehm il codice del cancello qual era anzi c'e' un codice", SP, "it", M, "noanswer", "", ""),
    # buried, English
    ("I'm setting up a new laptop and want to copy my keys over. Before I do, I need the details of the build server. "
     "How do I connect to it, and how much memory does it have?", BU, "en", M, "para", "m3", ""),
    ("Big deadline tomorrow and I can't concentrate at all. My headphones are on but the playlist is empty. "
     "What did I say I like listening to for focus?", BU, "en", M, "para", "m33", ""),
    ("Someone at work asked for laptop advice. I said I'd send my specs. Which laptop do I have?", BU, "en", M, "para", "m53", ""),
    ("The answers have been getting slower and I suspect the conversation is huge by now. I don't want to start over "
     "yet. How can I check how much of the context is used?", BU, "en", MAN, "para", "man:Context size and compaction", ""),
    ("I want to keep my notes organised by month. First thing is a new directory for December. How do I make one?",
     BU, "en", MAN, "para", "man:Writing and deleting files", ""),
    ("Someone on a forum asked how fast this thing is. I'd like real numbers. How do I measure the generation speed?",
     BU, "en", MAN, "para", "man:Speed and benchmarks", ""),
    ("I'm done for today and leaving the office. Everything is saved. What's the command to shut the machine down?",
     BU, "en", MAN, "sibling", "man:Power off and reboot", ""),
    ("I'm writing the weekly summary for my manager. The Acme part is still empty. What did we agree in the last call "
     "with them?", BU, "en", F, "pointer", "f:/home/meeting_acme.md", ""),
    ("I've got a free weekend and want to start a side project. I jotted some ideas down at some point. What were they?",
     BU, "en", F, "pointer", "f:/notes/idee.md", ""),
    ("I'm filling in a bug report and it asks for the exact model versions. Which models does the demo json list?",
     BU, "en", F, "table", "f:/demo/data.json", ""),
    ("I need a sick note for work this week. Who's my family doctor again?", BU, "en", M, "owner", "m50", ""),
    ("My girlfriend is away and I'm feeding her cat. I keep calling it the wrong name. What is her cat called?",
     BU, "en", M, "owner", "m108", ""),
    ("We're doing a family tree project at school and I need everyone's job. What does my brother do for work?",
     BU, "en", M, "owner", "m111", ""),
    ("I'm going away for a week and the neighbour will water things. Is there a plant on the balcony I usually forget?",
     BU, "en", M, "raw", "m126", ""),
    ("I'm booking the flights now and the site wants a seat preference. I can't remember what I usually choose. "
     "Window or aisle?", BU, "en", M, "raw", "m129", ""),
    ("It's half past five and I'm getting sleepy. There's coffee in the kitchen. Can I have a regular one at this hour?",
     BU, "en", M, "raw", "m132", ""),
    ("The e-bike battery is flat and my charger is broken. Does anybody nearby have a spare?", BU, "en", M, "raw", "m135", ""),
    ("We're invited to a seafood restaurant on Saturday. I said yes without thinking. Do I eat fish these days?",
     BU, "en", M, "temporal", "m67", ""),
    ("I want to plan my training for the spring. Remind me, what's the race I'm aiming for?", BU, "en", M, "temporal", "m69", ""),
    ("There's a parents' evening next week and I need to email the head teacher. Who runs the school now?",
     BU, "en", M, "temporal", "m65", ""),
    ("I'm planning to be out on Thursday. But I'm expecting a delivery. When is the package actually coming?",
     BU, "en", M, "contradiction", "m79", ""),
    ("I want to order flowers in advance. The shop needs the exact date. When is my mum's birthday?",
     BU, "en", M, "contradiction", "m85", ""),
    ("I'm printing the room signs for the parents' meeting. Which room did it end up in?", BU, "en", M, "contradiction", "m87", ""),
    ("I want to surprise my girlfriend this year. Last year I nearly missed it. When is her birthday?",
     BU, "en", M, "multihop", "m96", "m25"),
    ("I'm planning my December and need the school dates. When is the staff meeting the new head set up?",
     BU, "en", M, "multihop", "m105", "m65"),
    ("I have to send the export to Acme today. I don't have my contact's email at hand. What is it?",
     BU, "en", F, "multihop", "f:/demo/people.csv", "m97"),
    ("I'm reading through the demo scripts to learn Python. The stats one writes a file somewhere. Where does it write "
     "its output?", BU, "en", F, "table", "f:/demo/stats.py;m49", ""),
    ("I'm checking my budget for books. How much did I spend on books in November?", BU, "en", F, "table",
     "f:/home/spese_novembre.csv", ""),
    ("I'll be honest, your last answer was a wall of text. Did I tell you how I like explanations?", BU, "en", M, "hub", "m15", ""),
    ("The NAS is finally back online. Did I write down anything I still need to do with it?", BU, "en", F, "pointer",
     "f:/home/todo.md;f:/notes/todo.txt;m6", ""),
    ("My insurance renewal letter came today. I want to compare prices. How much did I pay for car insurance last year?",
     BU, "en", M, "noanswer", "", ""),
    ("I'm cooking for a few people tonight. One of them is coeliac. Which of my guests have allergies?", BU, "en", M, "noanswer", "", ""),
    # buried, Italian
    ("Domani ho la mattina libera e vorrei farmi vedere per la schiena. Non ricordo gli orari. Quando riceve il mio medico?",
     BU, "it", M, "para", "m37", ""),
    ("Ho collegato una tastiera nuova e le lettere accentate escono sbagliate. Mi sa che e' impostata in inglese. "
     "Come la metto in italiano?", BU, "it", MAN, "sibling", "man:Keyboard layout", ""),
    ("Stasera cucino per due e ho gia' comprato il guanciale. Mi manca solo da sapere le dosi. Quanta pasta devo buttare?",
     BU, "it", F, "pointer", "f:/home/ricetta_carbonara.txt", ""),
    ("Devo chiedere un permesso al lavoro e mi servono data e ora. Il dentista alla fine quando mi ha messo?",
     BU, "it", M, "temporal", "m60", ""),
    ("Il gatto oggi e' strano, non mangia. Vorrei portarlo a farlo vedere. Dov'e' il suo veterinario?",
     BU, "it", M, "multihop", "m51", "m11"),
    ("Sto facendo i conti di novembre. Mi sono ricordato di una cena fuori. Quanto avevo speso?", BU, "it", F, "table",
     "f:/home/spese_novembre.csv", ""),
    ("Sto compilando un modulo in comune e chiedono il codice fiscale. Me lo ricordi?", BU, "it", M, "noanswer", "", ""),
]


def queries():
    return [{"q": q, "style": st, "lang": lg, "pool": p, "cls": c, "gold": set(filter(None, g.split(";"))), "need": set(filter(None, n.split(";"))),
             "old": None, "split": "held-out"} for q, st, lg, p, c, g, n in SET]


def check():
    import memeval as Mv
    import rerankeval as rr
    ks = {k for k, _, _ in rr.corpus()}
    Q = queries()
    for r in Q:
        assert r["cls"] in Mv.CLASSES, r
        assert (not r["gold"]) == (r["cls"] == "noanswer"), r["q"]
        for g in r["gold"] | r["need"]:
            assert any(rr.ok(k, {g}) for k in ks), (r["q"], g)
    assert len({r["q"] for r in Q}) == len(Q), "duplicate query"
    T69 = {" ".join(r["q"].lower().split()) for r in Mv.queries()}
    assert not any(" ".join(r["q"].lower().split()) in T69 for r in Q), "a T69 question copied"
    by = {}
    for r in Q:
        by.setdefault((r["style"], r["lang"]), 0)
        by[(r["style"], r["lang"])] += 1
    print(f"ok: {len(Q)} queries, {sum(r['cls'] != 'noanswer' for r in Q)} answerable; " +
          ", ".join(f"{s} {l} {n}" for (s, l), n in sorted(by.items())))
    for c in Mv.CLASSES:
        print(f"  {c:13} {sum(r['cls'] == c for r in Q)}")


if __name__ == "__main__":
    if "--json" in sys.argv:
        json.dump([dict(r, gold=sorted(r["gold"]), need=sorted(r["need"])) for r in queries()],
                  open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1, ensure_ascii=False)
    else:
        check()
