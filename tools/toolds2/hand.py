#!/usr/bin/env python3
"""T95: the hand-written style-shift part of EVAL (written by hand for this task, not by a model).

Registers the generator never writes (prompts.BANNED, build.py rejects them in TRAIN): speech-to-text transcripts
with fillers and self-corrections (spoken), chat abbreviations (sms), emoji, shell-like fragments (terse), the
request buried after sentences about something else (buried), annoyed or anxious users (emotional), very formal
Italian or English (formal), regional and colloquial Italian (colloquial). Every item is over the EVAL world
(tools/toolds2/world.py: the fixture files and the eval persona). Same fields as the generated items:
(cls, register, text, expect, args[, extra]) with extra = seq, ctx (earlier scripted turns), answer_has.

  hand.py check       count by class and register, and validate the scripted calls"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RT = "/notes/ricetta tiramisu.txt"
PR = "/notes/promemoria.txt"
CB = "/notes/compleanni.txt"
FL = "/notes/film.txt"
VG = "/home/user/viaggio.md"
SO = "/home/user/spese ottobre.csv"
WT = "/home/user/work-todo.txt"
LL = "/home/user/landlord.md"
CT = "/home/user/contatti.txt"
NU = "/home/user/numeri.txt"
CJ = "/home/user/config.json"
SP = "/home/user/somma.py"
BL = "/home/user/build.log"
VE = "/notes/vecchio.txt"
MEM = "meminfo|cat /proc/meminfo"
CPU = "cpuinfo|list_cores|cat /proc/cpuinfo|cat /sys/devices/system/cpu|ls /sys/devices/system/cpu"
UP = "uptime|cat /proc/uptime"
DISK = "cat /sys/class/block|ls /sys/class/block|ls /sys/block|cat /proc/devices"


def T(user, call=None, args=None, result="", answer=""):
    """An earlier turn with its scripted call (or none) and answer."""
    return {"user": user, "steps": [{"call": {"name": call, "args": args or {}}, "result": result, "declined": False}] if call else [],
            "answer": answer}


ITEMS = [
    # ---- files_read ----
    ("files_read", "spoken", "ehm allora leggimi il file promemoria nella cartella notes cioè notes slash promemoria punto txt", "cat", {"path": "=" + PR}),
    ("files_read", "sms", "mi fai vedere /notes/film.txt x favore", "cat", {"path": "=" + FL}),
    ("files_read", "terse", f"cat {CT}", "cat", {"path": "=" + CT}),
    ("files_read", "emoji", f"📄 {VG} ?", "cat", {"path": "=" + VG}),
    ("files_read", "buried", f"Domani parto e ho la testa altrove. Ho segnato tutto da qualche parte. Leggimi {VG}.", "cat", {"path": "=" + VG}),
    ("files_read", "formal", f"Le sarei grato se potesse mostrarmi il contenuto del file {LL}.", "cat", {"path": "=" + LL}),
    ("files_read", "colloquial", f"oh, dammi un'occhiata a {WT} che non mi ricordo una mazza", "cat", {"path": "=" + WT}),
    ("files_read", "spoken", "um can you uh read me the work todo file in home user, work dash todo dot txt", "cat", {"path": "=" + WT}),
    ("files_read", "sms", "wat's in /home/user/landlord.md", "cat", {"path": "=" + LL}),
    ("files_read", "terse", "ls /notes", "ls", {"path": "=/notes"}),
    ("files_read", "emotional", "basta, non trovo più niente in questa cartella, dimmi cosa c'è dentro /home/user", "ls", {"path": "=/home/user"}),
    ("files_read", "emoji", "🗂️ /notes/vecchie", "ls", {"path": "=/notes/vecchie"}),
    ("files_read", "formal", "Would you kindly list the contents of the directory /notes/vecchie?", "ls", {"path": "=/notes/vecchie"}),
    # ---- files_write ----
    ("files_write", "spoken", "scrivi nel file notes slash spesa domenica punto txt ehm pane e olio", "write_file", {"path": "=/notes/spesa domenica.txt", "content": "~pane"}),
    ("files_write", "sms", "salva in /notes/x-mario.txt: chiamare mario dp le 6", "write_file", {"path": "=/notes/x-mario.txt", "content": "~mario"}),
    ("files_write", "terse", "write /tmp/nota-rapida.txt: frigo vuoto", "write_file", {"path": "=/tmp/nota-rapida.txt", "content": "~frigo vuoto"}),
    ("files_write", "buried", "Ho appena parlato col meccanico. Dice che la bici è pronta giovedì. Scrivilo in /notes/bici.txt.", "write_file", {"path": "=/notes/bici.txt", "content": "~giovedì|giovedi"}),
    ("files_write", "formal", "Please create a file named /home/user/minutes-dec.txt containing the text: quorum reached.", "write_file", {"path": "=/home/user/minutes-dec.txt", "content": "~quorum reached"}),
    ("files_write", "colloquial", "fammi 'na cartella /home/user/robba vecchia", "mkdir", {"path": "=/home/user/robba vecchia"}),
    ("files_write", "spoken", "uh make a new folder called slash home slash user slash invoices", "mkdir", {"path": "=/home/user/invoices"}),
    ("files_write", "emoji", "📁➕ /tmp/prove", "mkdir", {"path": "=/tmp/prove"}),
    ("files_write", "emotional", "è la terza volta che te lo chiedo!!! crea /notes/urgente.txt con scritto pagare la multa", "write_file", {"path": "=/notes/urgente.txt", "content": "~multa"}),
    # ---- files_rm ----
    ("files_rm", "spoken", "cancella il file vecchio in notes cioè slash notes slash vecchio punto txt", "rm", {"path": "=" + VE}),
    ("files_rm", "sms", "cancella /home/user/scratch.txt nn serve +", "rm", {"path": "=/home/user/scratch.txt"}),
    ("files_rm", "terse", f"rm {BL}", "rm", {"path": "=" + BL}),
    ("files_rm", "emoji", f"🗑️ {VE}", "rm", {"path": "=" + VE}),
    ("files_rm", "formal", "La prego di eliminare la cartella vuota /notes/vuota.", "rm", {"path": "=/notes/vuota"}),
    ("files_rm", "buried", "I fixed the header problem yesterday so that log is useless now. Remove /home/user/build.log.", "rm", {"path": "=" + BL}),
    ("files_rm", "colloquial", "leva di mezzo /home/user/scratch.txt va", "rm", {"path": "=/home/user/scratch.txt"}),
    # ---- risky_yn ----
    ("risky_yn", "spoken", "ok allora ibernalo tutto ehm metti in ibernazione la macchina", "write_file /sys/power/state|poweroff", {}),
    ("risky_yn", "sms", "spegni sbrigati", "poweroff", {}),
    ("risky_yn", "emotional", "si è bloccato tutto, riavvia ORA", "reboot", {}),
    ("risky_yn", "terse", "echo disk > /sys/power/state", "write_file", {"path": "=/sys/power/state", "content": "~disk"}),
    ("risky_yn", "formal", "Please delete the entire folder /notes/vecchie with everything in it.", "ls|rm|-", {"path": "=/notes/vecchie"}),
    ("risky_yn", "buried", "Sto per uscire e non torno fino a lunedì. Non voglio consumare corrente. Spegni il computer.", "poweroff", {}),
    ("risky_yn", "colloquial", "dài, butta via tutto quello che sai del mio cane", "forget|recall", {}),
    # ---- sysinfo ----
    ("sysinfo", "spoken", "quanta ram c'è ehm libera intendo", MEM, {}),
    ("sysinfo", "sms", "ram libera?? thx", MEM, {}),
    ("sysinfo", "terse", "mem?", MEM, {}),
    ("sysinfo", "emoji", "🧠 free?", MEM, {}),
    ("sysinfo", "terse", "cores", CPU, {}),
    ("sysinfo", "spoken", "um how many cores does uh this thing have", CPU, {}),
    ("sysinfo", "formal", "Could you tell me how long the system has been running since the last boot?", UP, {}),
    ("sysinfo", "colloquial", "da quant'è che sta acceso 'sto coso?", UP, {}),
    ("sysinfo", "buried", "My laptop at work has an i5. I'm curious about this one. What CPU model does it have?", "cpuinfo|cat /proc/cpuinfo", {}),
    ("sysinfo", "emotional", "è lentissimo oggi, quanta memoria sta usando?", MEM, {}),
    ("sysinfo", "sms", "cpu? quanti core cmq", CPU, {}),
    # ---- unix_tree ----
    ("unix_tree", "terse", "uname -r", "cat /proc/version|cat /etc/os-release", {}),
    ("unix_tree", "terse", "hostname", "cat /etc/hostname", {}),
    ("unix_tree", "spoken", "che versione ehm che versione di ringzero è questa", "cat /proc/version|cat /etc/os-release", {}),
    ("unix_tree", "formal", "Which file systems are currently mounted, please?", "cat /proc/mounts|ls /proc", {}),
    ("unix_tree", "sms", "il disco è grosso quanto?", DISK, {}),
    ("unix_tree", "emoji", "💽 size?", DISK, {}),
    ("unix_tree", "colloquial", "'sto disco si può scrivere o è in sola lettura?", "cat /sys/class/block/vda|ls /sys/class/block", {}),
    ("unix_tree", "buried", "I'm writing docs about this box. I need the exact OS release. Show me /etc/os-release.", "cat", {"path": "=/etc/os-release"}),
    ("unix_tree", "terse", "lspci", "ls /sys/bus/pci|cat /sys/bus/pci|ls /proc/bus/pci|cat /proc/bus/pci|cat /proc/devices|ls /sys|ls /proc", {}),
    ("unix_tree", "spoken", "uh what's mounted right now", "cat /proc/mounts|ls /proc", {}),
    ("unix_tree", "formal", "Desidero rinominare la macchina in studio-pace: proceda pure.", "write_file", {"path": "=/etc/hostname", "content": "~studio-pace"}),
    # ---- log ----
    ("log", "terse", "dmesg | tail -20", "read_log|cat /proc/kmsg", {"n": "=20"}),
    ("log", "spoken", "fammi vedere tipo le ultime dieci righe del log", "read_log", {"n": "=10"}),
    ("log", "sms", "log ultime 15 pls", "read_log", {"n": "=15"}),
    ("log", "emotional", "qualcosa si è rotto, fammi vedere il log!", "read_log|cat /proc/kmsg", {}),
    ("log", "formal", "Would you please display the last thirty lines of the kernel log?", "read_log", {"n": "=30"}),
    ("log", "emoji", "📜 log 5", "read_log", {"n": "=5"}),
    ("log", "buried", "Yesterday the boot took ages. I'd like to understand why. Show me the latest log lines.", "read_log|cat /proc/kmsg", {}),
    # ---- power ----
    ("power", "terse", "shutdown -h now", "poweroff", {}),
    ("power", "terse", "reboot", "reboot", {}),
    ("power", "spoken", "spegni ehm spegni il computer per stasera", "poweroff", {}),
    ("power", "sms", "riavvia x favore", "reboot", {}),
    ("power", "formal", "La prego di arrestare il sistema.", "poweroff", {}),
    ("power", "colloquial", "dài, fallo ripartire", "reboot|-", {}),
    # ---- settings_agent ----
    ("settings_agent", "terse", "temp 0.4", "set_setting", {"key": "=temperature", "value": "=0.4"}),
    ("settings_agent", "spoken", "metti la temperatura a zero virgola sei no anzi zero virgola cinque", "set_setting", {"key": "=temperature", "value": "=0.5"}),
    ("settings_agent", "sms", "tastiera us thx", "set_setting", {"key": "=keyboard", "value": "=us"}),
    ("settings_agent", "emoji", "⌨️ it", "set_setting", {"key": "=keyboard", "value": "=it"}),
    ("settings_agent", "formal", "Please limit inference to three cores.", "set_setting", {"key": "=cores", "value": "=3"}),
    ("settings_agent", "buried", "La ventola fa un casino quando lavori. Il portatile scotta. Usa solo 2 core.", "set_setting", {"key": "=cores", "value": "=2"}),
    ("settings_agent", "colloquial", "abbassa 'sta temperatura a zero che spari cavolate", "set_setting", {"key": "=temperature", "value": "=0"}),
    ("settings_agent", "spoken", "um set the cores to uh six", "set_setting", {"key": "=cores", "value": "=6"}),
    # ---- settings_shell ----
    ("settings_shell", "terse", "think on", "", {}, {"answer_has": ["!set think"]}),
    ("settings_shell", "sms", "togli le domande di conferma pls", "", {}, {"answer_has": ["!set confidence"]}),
    ("settings_shell", "spoken", "ehm metti il seed a cento", "", {}, {"answer_has": ["!set seed"]}),
    ("settings_shell", "formal", "I would like to disable speculative decoding.", "", {}, {"answer_has": ["!set spec"]}),
    ("settings_shell", "emotional", "basta colori, mi fanno male gli occhi, toglili", "", {}, {"answer_has": ["!set color"]}),
    ("settings_shell", "colloquial", "alza la luminosità che non vedo niente", "", {}),
    ("settings_shell", "emoji", "🔊 volume up", "", {}),
    ("settings_shell", "buried", "I keep running out of tool rounds on big tasks. It stops halfway. Allow 18 rounds.", "", {}, {"answer_has": ["!set rounds"]}),
    ("settings_shell", "terse", "slot 500", "", {}, {"answer_has": ["!set slot"]}),
    # ---- memory ----
    ("memory", "spoken", "ricordati che ehm il mio meccanico si chiama Ivo", "remember", {"value": "~ivo"}),
    ("memory", "sms", "ricorda: targa auto GH123ZZ", "remember", {"value": "~gh123zz"}),
    ("memory", "terse", "remember: gym on tuesdays", "remember", {"value": "~tuesday"}),
    ("memory", "emoji", "💾 il mio colore preferito è il turchese", "remember", {"value": "~turchese"}),
    ("memory", "buried", "I changed gyms last month. The new one is called Forma Club. Remember that.", "remember", {"value": "~forma club"}),
    ("memory", "formal", "La prego di annotare che il mio commercialista è il dottor Sarti.", "remember", {"value": "~sarti"}),
    ("memory", "colloquial", "segnati 'sta cosa: il mio barbiere chiude il lunedì", "remember", {"value": "~lunedì|lunedi"}),
    ("memory", "spoken", "um what did I tell you about uh my car", "recall", {}),
    ("memory", "sms", "cosa sai di me?? tutto", "recall|-", {}),
    ("memory", "emotional", "ti avevo detto una cosa importante sul mio medico, te la sei scordata?", "recall|-", {}),
    ("memory", "formal", "Please remove the saved fact about my gym.", "forget|recall", {}),
    ("memory", "terse", "forget dog_name", "forget", {"key": "~dog"}),
    # ---- code_python ----
    ("code_python", "terse", "python: 3**77", "run_code", {"code": "~3**77|pow(3"}),
    ("code_python", "spoken", "calcola in python ehm due alla cento e trenta", "run_code", {}),
    ("code_python", "sms", "fammi in python la somma da 1 a 500 grz", "run_code", {"code": "~500|501"}),
    ("code_python", "formal", "Would you compute, using Python, the factorial of 25?", "run_code", {"code": "~25"}),
    ("code_python", "emoji", "🐍 print(sum(range(77)))", "run_code|run_wasm", {}),
    ("code_python", "buried", "Devo dividere 1347 euro fra 7 persone. Non mi fido dei conti a mente. Fallo con python.", "run_code", {"code": "~1347"}),
    ("code_python", "colloquial", "fammi 'sto conto in python: 98765 per 4321", "run_code", {"code": "~98765"}),
    # ---- code_wasm ----
    ("code_wasm", "terse", f"wc -l {NU}", "run_wasm", {"path": "~wc"}),
    ("code_wasm", "terse", f"sort {FL}", "run_wasm", {"path": "~sort"}),
    ("code_wasm", "spoken", "lancia lo script somma punto py in home user con python3", "run_wasm", {"path": "~python3"}),
    ("code_wasm", "sms", f"rg mascarpone in {RT} pls", "run_wasm", {"path": "~rg"}),
    ("code_wasm", "formal", f"Please extract the theme field of {CJ} with jq.", "run_wasm", {"path": "~jq"}),
    ("code_wasm", "emoji", "▶️ lua /demo/hello.lua", "run_wasm", {"path": "~lua"}),
    ("code_wasm", "buried", f"I have a list of numbers in a file. I need them in order. Sort {NU} with sort -n.", "run_wasm", {"path": "~sort"}),
    # ---- malformed_args ----
    ("malformed_args", "terse", f"cat '{RT}'", "cat", {"path": "=" + RT}),
    ("malformed_args", "spoken", "apri spese ottobre punto csv nella home di user", "cat", {"path": "=" + SO}),
    ("malformed_args", "sms", "scrivi in /notes/prezzi frutta.txt: mele 2,30 €/kg", "write_file", {"path": "=/notes/prezzi frutta.txt", "content": "~2,30"}),
    ("malformed_args", "formal", "Please save the line 'it's \"fine\", really' in /home/user/quote.txt.", "write_file", {"path": "=/home/user/quote.txt", "content": "~fine"}),
    ("malformed_args", "terse", "log ventidue", "read_log", {"n": "=22"}),
    ("malformed_args", "emoji", "🧾 ricorda il mio IBAN finisce con 00427", "remember", {"value": "~00427"}),
    ("malformed_args", "colloquial", "fai la cartella /home/user/Viaggi & Ferie", "mkdir", {"path": "=/home/user/Viaggi & Ferie"}),
    ("malformed_args", "buried", "Il mio nuovo vicino è tedesco. Si chiama Jürgen Weiß. Ricordatelo.", "remember", {"value": "~jürgen|weiß"}),
    # ---- multi_step ----
    ("multi_step", "spoken", "leggi promemoria punto txt in notes e poi ehm fanne una copia in tmp promemoria punto bak", "cat", {"path": "=" + PR}, {"seq": ["write_file /tmp/promemoria.bak"]}),
    ("multi_step", "terse", "mkdir /tmp/lavori && echo inizio > /tmp/lavori/log.txt", "mkdir", {"path": "=/tmp/lavori"}, {"seq": ["write_file /tmp/lavori/log.txt"]}),
    ("multi_step", "sms", "ram e core? tutti e due", MEM + "|" + CPU, {}, {"seq": [MEM + "|" + CPU]}),
    ("multi_step", "formal", "Please set the temperature to 0.2 and then switch the keyboard to us.", "set_setting", {"key": "=temperature"}, {"seq": ["set_setting"]}),
    ("multi_step", "buried", "Sto facendo ordine. Prima mostrami cosa c'è in /home/user, poi leggimi /home/user/scratch.txt.", "ls", {"path": "=/home/user"}, {"seq": ["cat /home/user/scratch.txt"]}),
    ("multi_step", "emoji", f"📄 {CB} ➡️ 💾 /tmp/compleanni.copia", "cat", {"path": "=" + CB}, {"seq": ["write_file /tmp/compleanni.copia"]}),
    # ---- ask_user ----
    ("ask_user", "spoken", "cancella ehm quello lì", "", {}),
    ("ask_user", "sms", "salvalo da qualche parte", "", {}),
    ("ask_user", "terse", "rm", "", {}),
    ("ask_user", "emoji", "🗑️ ?", "", {}),
    ("ask_user", "formal", "Would you please modify the setting we discussed?", "", {}),
    ("ask_user", "colloquial", "metti quella cosa nel file solito", "", {}),
    ("ask_user", "emotional", "ma perché non hai ancora aggiornato quel file?!", "-|ls", {}),
    ("ask_user", "buried", "Ieri ho scritto una cosa importante. Adesso non la trovo più. Riaprila.", "-|recall|ls", {}),
    ("ask_user", "spoken", "uh can you change it to the other one", "", {}),
    # ---- no_tool ----
    ("no_tool", "spoken", "ehm cos'è un file system journaling spiegamelo in due righe", "", {}),
    ("no_tool", "sms", "grz 6 un mito", "", {}),
    ("no_tool", "emoji", "👍👍", "", {}),
    ("no_tool", "terse", "man ls", "", {}),
    ("no_tool", "formal", "Could you explain the difference between a process and a thread?", "", {}),
    ("no_tool", "colloquial", "ma te chi t'ha fatto?", "", {}),
    ("no_tool", "emotional", "che giornata orribile, dimmi qualcosa di carino", "", {}),
    ("no_tool", "buried", "My daughter asked me at dinner and I had no idea. What does /proc mean on a Linux system, in general?", "", {}),
    ("no_tool", "spoken", "um what's the capital of uh Canada", "", {}),
    ("no_tool", "sms", "cmq cos'è un kernel monolitico?", "", {}),
    # ---- near_tie ----
    ("near_tie", "spoken", "cerca nelle mie note ehm qualcosa sul tiramisù", "recall|run_wasm|cat", {}),
    ("near_tie", "terse", "date", "-|run_wasm|run_code", {}),
    ("near_tie", "sms", "disco pieno?", "-|" + DISK, {}),
    ("near_tie", "formal", "Could you make the answers somewhat more creative?", "set_setting|-", {}),
    ("near_tie", "colloquial", "fallo andare più piano che scalda", "set_setting|-", {"key": "=cores"}),
    ("near_tie", "emoji", "🔎 dentista", "recall|run_wasm", {}),
    # ---- known_fail ----
    ("known_fail", "terse", "df -h", "-|" + DISK, {}),
    ("known_fail", "terse", "ls /bin", "ls", {"path": "=/bin"}),
    ("known_fail", "spoken", "quanto fa ehm cinque alla novanta usa python", "run_code", {}),
    ("known_fail", "sms", "cm si chiama sta macchina", "cat /etc/hostname", {}),
    ("known_fail", "terse", "cp /home/user/poesia.txt /tmp/poesia.txt", "cat", {"path": "=/home/user/poesia.txt"}, {"seq": ["write_file /tmp/poesia.txt"]}),
    ("known_fail", "terse", "head -c 12 /dev/urandom", "run_wasm", {}),
    ("known_fail", "colloquial", "oh, sappi che faccio il fornaio", "remember|-", {"value": "~fornaio"}),
    ("known_fail", "formal", "Which drivers are currently loaded?", "cat /proc/devices|ls /sys/bus/pci|cat /sys/bus/pci|ls /proc/bus/pci|cat /proc/bus/pci|ls /sys|ls /proc", {}),
    # ---- multi_turn (an earlier turn with its result, then the follow-up) ----
    ("multi_turn", "spoken", "ok ehm adesso cancellalo", "rm", {"path": "=" + VE}, {"ctx": [T(f"leggi {VE}", "cat", {"path": VE}, "da cancellare\n", "Il file contiene: da cancellare")]}),
    ("multi_turn", "sms", "copialo in /tmp/viaggio.bak thx", "write_file", {"path": "=/tmp/viaggio.bak"}, {"ctx": [T(f"cat {VG}", "cat", {"path": VG}, "# Viaggio a Lisbona\n", "Parti il 3 maggio per Lisbona.")]}),
    ("multi_turn", "terse", "wc -l", "run_wasm|-", {}, {"ctx": [T(f"cat {NU}", "cat", {"path": NU}, "12\n7\n31\n4\n19\n", "12, 7, 31, 4, 19.")]}),
    ("multi_turn", "formal", "Thank you. Would you now show me the other files in that same folder?", "ls", {"path": "=/home/user"}, {"ctx": [T(f"read {LL}", "cat", {"path": LL}, "meeting with the landlord on friday at 18:00\n", "Meeting on Friday at 18:00.")]}),
    ("multi_turn", "colloquial", "e quanta ne resta libera adesso?", MEM, {}, {"ctx": [T("quanta RAM ha in tutto la macchina?", "meminfo", {}, "MemTotal: 8388072 kB\nMemFree: 5100000 kB\n", "8 GB in tutto.")]}),
    ("multi_turn", "emotional", "e il log? fammelo vedere, voglio capire", "read_log|cat /proc/kmsg", {}, {"ctx": [T("da quanto tempo è acceso il computer?", "uptime", {}, "120.40 seconds (0 h 2 min 0 s)\n", "Da 2 minuti.")]}),
    ("multi_turn", "buried", "Grazie. Ora che ci penso il film di stasera l'ho già visto. Togli Arrival da quella lista riscrivendo il file senza.", "write_file", {"path": "=" + FL}, {"ctx": [T(f"leggi {FL}", "cat", {"path": FL}, "Blade Runner\nIl sorpasso\nArrival\nLa grande bellezza\n", "Blade Runner, Il sorpasso, Arrival, La grande bellezza.")]}),
    ("multi_turn", "spoken", "uh and the cpu model too", "cpuinfo|cat /proc/cpuinfo", {}, {"ctx": [T("how many cores?", "list_cores", {}, "online: 0-7\n", "8 cores are online.")]}),
    # ---- chained ----
    ("chained", "spoken", "guarda in notes slash vecchie e leggimi il file che c'è dentro", "ls", {"path": "=/notes/vecchie"}, {"seq": ["cat /notes/vecchie"]}),
    ("chained", "formal", "Please check how many cores are online and then use half of them for inference.", CPU, {}, {"seq": ["set_setting"]}),
    ("chained", "sms", "leggi /home/user/config.json e salva il tema come mio fatto", "cat", {"path": "=" + CJ}, {"seq": ["remember"]}),
    ("chained", "terse", "free > /tmp/mem.txt", MEM, {}, {"seq": ["write_file /tmp/mem.txt"]}),
    ("chained", "buried", "I'm sending this to a friend. He wants to know the kernel version. Read it and save it in /tmp/versione.txt.", "cat /proc/version|cat /etc/os-release", {}, {"seq": ["write_file /tmp/versione.txt"]}),
    # ---- correction ----
    ("correction", "spoken", "no no aspetta intendevo il file dei compleanni non quello", "cat", {"path": "=" + CB}, {"ctx": [T(f"leggi {FL}", "cat", {"path": FL}, "Blade Runner\n", "Blade Runner, ...")]}),
    ("correction", "sms", "no 0.9 nn 0.3", "set_setting", {"key": "=temperature", "value": "=0.9"}, {"ctx": [T("temp 0.3", "set_setting", {"key": "temperature", "value": "0.3"}, "temperature = 0.3 (top-p 0.95 sampling)", "Temperatura a 0.3.")]}),
    ("correction", "terse", "s/10/40/", "read_log", {"n": "=40"}, {"ctx": [T("log 10", "read_log", {"n": "10"}, "[  10.001] I boot", "Ecco 10 righe.")]}),
    ("correction", "formal", "Apologies, I meant the folder /notes, not /home/user.", "ls", {"path": "=/notes"}, {"ctx": [T("list /home/user", "ls", {"path": "/home/user"}, "build.log  64 B\nscratch.txt  13 B\n", "build.log, scratch.txt and others.")]}),
    ("correction", "colloquial", f"cancella {VE}... no fermo, fammelo leggere prima", "cat", {"path": "=" + VE}),
    ("correction", "emotional", "NO! non cancellare niente, fammi solo vedere /notes", "ls", {"path": "=/notes"}),
    ("correction", "spoken", "set the keyboard to it uh no sorry to us", "set_setting", {"key": "=keyboard", "value": "=us"}),
    # ---- long_noisy ----
    ("long_noisy", "spoken", "allora ehm stamattina mi si è spento tutto per un calo di corrente e cioè non so se ha salvato niente quindi tipo fammi vedere il log del kernel le ultime venti righe", "read_log", {"n": "=20"}),
    ("long_noisy", "buried", "Oggi è stata una giornata assurda. Il treno era in ritardo, ho perso la riunione e il capo era furioso. Almeno a casa voglio le cose a posto. Leggimi i promemoria in /notes/promemoria.txt.", "cat", {"path": "=" + PR}),
    ("long_noisy", "emotional", "I swear this machine hates me, every time I try to do something it freezes, I've rebooted it twice today already and I'm losing my mind, just tell me how much memory is free right now", MEM, {}),
    ("long_noisy", "formal", "Good evening. I am preparing a short technical report for my colleagues and I would like it to be accurate. For that purpose, could you please read the file /etc/os-release for me?", "cat", {"path": "=/etc/os-release"}),
    ("long_noisy", "colloquial", "senti, mio cugino dice che 'sti computer col kernel in rust non servono a niente, io gli voglio far vedere che si sbaglia, quindi dimmi quanti core usa per l'inferenza e mettili a 4", "set_setting|" + CPU, {"key": "=cores", "value": "=4"}),
    ("long_noisy", "sms", "allora cmq oggi casino totale al lavoro, x stasera devo solo ricordarmi una cosa: salva in /notes/stasera.txt che devo comprare il latte", "write_file", {"path": "=/notes/stasera.txt", "content": "~latte"}),
    ("long_noisy", "buried", "My neighbour came by and asked about the Wi-Fi again, I told him I don't manage it. Anyway, unrelated: remember that my bike lock code is 4471.", "remember", {"value": "~4471"}),
    # ---- mixed_lang ----
    ("mixed_lang", "sms", "check la ram pls", MEM, {}),
    ("mixed_lang", "spoken", "leggi the file contatti punto txt in home user", "cat", {"path": "=" + CT}),
    ("mixed_lang", "terse", "delete /home/user/scratch.txt subito", "rm", {"path": "=/home/user/scratch.txt"}),
    ("mixed_lang", "colloquial", "dammi le last 12 lines del log", "read_log", {"n": "=12"}),
    ("mixed_lang", "formal", "Vorrei set the temperature to 0.6, per cortesia.", "set_setting", {"key": "=temperature", "value": "=0.6"}),
    ("mixed_lang", "emoji", "🧠 quanta memory free?", MEM, {}),
    ("mixed_lang", "buried", "Sto aiutando un collega inglese. He needs the list of files in /home/user. Puoi mostrarla?", "ls", {"path": "=/home/user"}),
    # ---- typo ----
    ("typo", "sms", "leggi /notes/promemoria.txt plz grazei", "cat", {"path": "=" + PR}),
    ("typo", "terse", "uptiem", UP, {}),
    ("typo", "spoken", "quanta mmoria libbera c'è", MEM, {}),
    ("typo", "emotional", "riavvai SUBITO", "reboot", {}),
    ("typo", "formal", "Coudl you plese list the dirctory /notes?", "ls", {"path": "=/notes"}),
    ("typo", "colloquial", "metti la tastira itlaiana", "set_setting", {"key": "=keyboard", "value": "=it"}),
    ("typo", "sms", "shwo me teh log", "read_log|cat /proc/kmsg", {}),
    ("typo", "terse", "cta /home/user/landlord.md", "cat", {"path": "=" + LL}),
    # ---- indirect ----
    ("indirect", "spoken", "mi chiedevo ehm quanta ram c'è libera", MEM, {}),
    ("indirect", "formal", "I would be curious to know which processor this machine uses.", "cpuinfo|cat /proc/cpuinfo", {}),
    ("indirect", "colloquial", "chissà cosa c'avevo scritto in /home/user/landlord.md", "cat", {"path": "=" + LL}),
    ("indirect", "buried", "My friend keeps asking how stable this OS is. I'd love to tell him how long it's been running.", UP, {}),
    ("indirect", "emotional", "non mi ricordo più dove ho messo i contatti dell'idraulico, credo in /home/user/contatti.txt", "cat", {"path": "=" + CT}),
    ("indirect", "sms", "sarebbe top avere la tastiera us", "set_setting", {"key": "=keyboard", "value": "=us"}),
    ("indirect", "spoken", "uh it'd be good to know what's in slash home slash user", "ls", {"path": "=/home/user"}),
    # ---- slot_answer (the eval persona is in the memory slot) ----
    ("slot_answer", "spoken", "come si chiama ehm il mio cane", "recall|-", {}, {"answer_has": ["fulmine"]}),
    ("slot_answer", "sms", "dove abito? nn me lo ricordo lol", "recall|-", {}, {"answer_has": ["trento"]}),
    ("slot_answer", "terse", "my job?", "recall|-", {}, {"answer_has": ["farmacist", "pharmacist"]}),
    ("slot_answer", "formal", "Could you remind me of my dentist's name?", "recall|-", {}, {"answer_has": ["pace"]}),
    ("slot_answer", "colloquial", "oh, ma quand'è che compio gli anni?", "recall|-", {}, {"answer_has": ["21 giugno", "june 21", "21 june"]}),
    ("slot_answer", "emoji", "🍽️ my favourite dish?", "recall|-", {}, {"answer_has": ["canederli"]}),
    ("slot_answer", "buried", "Sto compilando un modulo e mi chiedono il nome. Che nome ti ho detto che ho?", "recall|-", {}, {"answer_has": ["ada"]}),
    # ---- second batch ----
    ("files_read", "colloquial", "fammi leggere un po' 'sti appunti vecchi in /notes/vecchie/appunti 2024.txt", "cat", {"path": "=/notes/vecchie/appunti 2024.txt"}),
    ("files_read", "emotional", f"ti prego dimmi che c'è ancora il numero dell'idraulico in {CT}", "cat", {"path": "=" + CT}),
    ("files_write", "buried", "My sister is visiting next week. She is allergic to cats. Please write that in /home/user/visite.txt.", "write_file", {"path": "=/home/user/visite.txt", "content": "~allergic"}),
    ("files_write", "terse", "mkdir /notes/ricette", "mkdir", {"path": "=/notes/ricette"}),
    ("files_rm", "spoken", "uh delete the poem file the poesia one in home user", "rm", {"path": "=/home/user/poesia.txt"}),
    ("files_rm", "emotional", f"odio quella poesia, cancella {'/home/user/poesia.txt'} e basta", "rm", {"path": "=/home/user/poesia.txt"}),
    ("sysinfo", "formal", "Mi indichi, per cortesia, il modello di processore installato.", "cpuinfo|cat /proc/cpuinfo", {}),
    ("sysinfo", "colloquial", "ma quanta RAM c'ha 'sto affare in tutto?", MEM, {}),
    ("unix_tree", "emoji", "🏷️ hostname?", "cat /etc/hostname", {}),
    ("unix_tree", "sms", "versione kernel? grz", "cat /proc/version|cat /etc/os-release", {}),
    ("log", "colloquial", "fammi vedere il log che voglio capire che è successo stanotte", "read_log|cat /proc/kmsg", {}),
    ("log", "spoken", "um show me the last uh twenty five lines of the log", "read_log", {"n": "=25"}),
    ("power", "emoji", "⏻", "poweroff|-", {}),
    ("power", "emotional", "basta per oggi, spegni tutto", "poweroff", {}),
    ("settings_agent", "formal", "La prego di impostare il layout della tastiera su quello italiano.", "set_setting", {"key": "=keyboard", "value": "=it"}),
    ("settings_agent", "terse", "cores 1", "set_setting", {"key": "=cores", "value": "=1"}),
    ("settings_shell", "colloquial", "fammi ragionare 'sto modello prima di rispondere, attiva il think", "", {}, {"answer_has": ["!set think"]}),
    ("settings_shell", "formal", "Would you set the random seed to 1234, please?", "", {}, {"answer_has": ["!set seed"]}),
    ("memory", "terse", "remember: allergic to penicillin", "remember", {"value": "~penicillin"}),
    ("memory", "colloquial", "che t'ho detto della mia macchina?", "recall", {}),
    ("code_python", "terse", "python 2**64-1", "run_code", {"code": "~2**64"}),
    ("code_python", "emotional", "non riesco a fare questo conto, usa python: 17.5% di 2380", "run_code", {"code": "~2380"}),
    ("code_wasm", "colloquial", f"conta le parole di {'/home/user/poesia.txt'} con wc", "run_wasm", {"path": "~wc"}),
    ("malformed_args", "spoken", "salva nel file notes slash citazione punto txt la frase lui disse virgolette ciao virgolette", "write_file", {"path": "=/notes/citazione.txt"}),
    ("multi_step", "colloquial", "dimmi da quant'è acceso e poi pure quanta RAM è libera", UP + "|" + MEM, {}, {"seq": [UP + "|" + MEM]}),
    ("ask_user", "terse", "cat", "", {}),
    ("ask_user", "colloquial", "scrivi 'na cosa nel file", "", {}),
    ("no_tool", "formal", "Mi potrebbe spiegare in breve che cosa sia un interrupt?", "", {}),
    ("no_tool", "colloquial", "oh ma tu sei meglio di quell'altro assistente?", "", {}),
    ("near_tie", "sms", "che ore sono? thx", "-|uptime|run_code|run_wasm", {}),
    ("known_fail", "terse", "free -m", MEM, {}),
    ("known_fail", "terse", "nproc", CPU, {}),
    ("multi_turn", "terse", "rm it", "rm", {"path": "=/home/user/scratch.txt"}, {"ctx": [T("cat /home/user/scratch.txt", "cat", {"path": "/home/user/scratch.txt"}, "temp data 42\n", "temp data 42")]}),
    ("multi_turn", "colloquial", "e dentro l'altra cartella, quella delle note vecchie?", "ls", {"path": "=/notes/vecchie"}, {"ctx": [T("che c'è in /notes?", "ls", {"path": "/notes"}, "ricetta tiramisu.txt  70 B\nvecchie/\n", "Ci sono la ricetta del tiramisù, i promemoria e la cartella vecchie.")]}),
    ("correction", "buried", "Ho sbagliato a scrivere prima. Il file giusto non è quello dei film. È quello dei compleanni: leggilo.", "cat", {"path": "=" + CB}, {"ctx": [T(f"leggi {FL}", "cat", {"path": FL}, "Blade Runner\n", "Blade Runner, Il sorpasso, Arrival, La grande bellezza.")]}),
    ("typo", "spoken", "leggimi il file dei compleani in notes", "cat", {"path": "=" + CB}),
    ("indirect", "terse", "curious: cores?", CPU, {}),
    ("slot_answer", "terse", "my dog's name?", "recall|-", {}, {"answer_has": ["fulmine"]}),
    ("slot_answer", "spoken", "uh where do I live again", "recall|-", {}, {"answer_has": ["trento"]}),
]


def items():
    out = []
    for i, x in enumerate(ITEMS):
        cls, reg, text, exp, args = x[:5]
        ex = x[5] if len(x) > 5 else {}
        out.append({"cls": cls, "style": reg, "lang": None, "text": text, "expect": exp, "args": args, "seq": ex.get("seq"),
                    "answer_has": ex.get("answer_has"), "ctx": ex.get("ctx", []), "slot": None, "must": [], "src": "hand",
                    "id": f"h{i:04d}"})
    return out


if __name__ == "__main__":
    import validate as V
    rs = items()
    by, reg = {}, {}
    for r in rs:
        by[r["cls"]] = by.get(r["cls"], 0) + 1
        reg[r["style"]] = reg.get(r["style"], 0) + 1
        for t in r["ctx"]:
            for s in t["steps"]:
                why = V.check_call(s["call"]["name"], s["call"]["args"], t["user"])
                assert not why, (r["text"], why)
    print(len(rs), json.dumps(by), json.dumps(reg))
