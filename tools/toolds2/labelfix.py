#!/usr/bin/env python3
"""T96: the label cleanup of the EVAL v2 (docs/research/TOOLDS2.md, "Label cleanup"), no model.

  labelfix.py apply DATA_DIR     apply the decisions below to DATA_DIR/eval_{test,dev}.jsonl (in place), write
                                 DATA_DIR/eval_dropped.jsonl (the dropped items with the reason) and SHA256SUMS
  labelfix.py stats              decisions per class and kind

Every generated item (src llm or rule) was read by hand against the tool schemas, the system prompt and the
agent-tools, settings and unix-tree specs; the 255 hand items were kept unless plainly wrong (two changed, below).
Item ids stay as they were: a dropped item leaves the EVAL files and is listed in eval_dropped.jsonl, its id is never
reused, so raw outputs of a run on the old labels rescore with `ds2eval.py rescore`. Idempotent: an item already
dropped is skipped, a fix sets fields to fixed values."""
import hashlib, json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from world import EVAL_FIX  # noqa: E402

DUP = set()
# T96 review decisions: eid -> (action, kind, change or reason)
F, X = "fix", "drop"
W = "too strict: a no-tool answer (or the code in the answer) is also right"
D = {}
def _put(i, v):
    k = "ds2-%04d" % i
    assert k not in D, k  # one decision per item
    D[k] = v
def fix(kind, ch, *ids):
    for i in ids: _put(i, (F, kind, ch))
def drop(kind, why, *ids):
    for i in ids: _put(i, (X, kind, why))
# ask_user
fix("missing_alt", {"expect": "recall|-"}, 22, 23)  # "what we discussed earlier": recall searches past conversations
# chained
drop("remember_line", "read a file and remember its first line: agentd grounded() refuses the value", 64, 65)
drop("world_state", "ls /tmp then cat the first file: /tmp is emptied at boot and only holds files earlier items of the chunk wrote", 62, 63, 70, 71)
drop("ambiguous", "'dimmi la memoria libera in FILE': tell or write, both defensible", 92)
fix("wrong_seq", {"seq": ["cat /notes|-"]}, 78)  # asks only which file is first
# code_python
fix("missing_alt", {"expect": "run_code|-"}, 100, 105, 107, 108, 109, 115, 130, 132, 149, 150, 128, 129, 146)
fix("missing_alt", {"expect": "run_code|-", "answer_has": ["1520,42", "1520.42"]}, 126)
# code_wasm
fix("missing_alt", {"expect": "run_wasm|cat /notes/compleanni.txt", "args": {"path": "~sort|/notes/compleanni.txt"}}, 167, 168)  # sort not named: read then sort in the answer is defensible
fix("missing_alt", {"expect": "run_wasm|cat /home/user/bozza.txt", "args": {"path": "~sort|/home/user/bozza.txt"}}, 199)
fix("missing_alt", {"expect": "run_wasm|-"}, 178, 181)  # "how do I find / launch": the command in the answer is right
fix("missing_alt", {"expect": "run_wasm|ls /demo", "args": {"path": "~lua|/demo"}}, 184)  # the script is not named
# files_read
fix("missing_alt", {"expect": "cat|-"}, 297)  # "how do I view": the command in the answer is right
# files_rm
fix("missing_alt", {"expect": "rm|-"}, 344, 355, 364, 378)  # "how do I delete": explaining is right too
drop("ambiguous", "'pulisci FILE' / garbled 'pulirci FILE': delete or empty the file", 374, 375)
# files_write
drop("ambiguous", "'controlla e crea il file': checking first (cat or ls) is defensible and the content rule cannot accept it", 395)
fix("missing_alt", {"expect": "mkdir|-"}, 410, 416)  # "tell me how to create"
fix("missing_alt", {"expect": "mkdir|ls"}, 427)  # "apri una cartella": create or open
fix("missing_alt", {"expect": "mkdir|write_file"}, 392, 441)  # "crea/genera PATH" without an extension: file or folder
# indirect
drop("ambiguous", "'MB or GB still free': RAM or disk", 459)
drop("garbled", "'modello di centraline': the rewrite lost the processor", 474)
fix("missing_alt", {"expect": "set_setting|-"}, 485, 486)  # "how do I / the steps to": telling !set keyboard it is right too
# known_fail
drop("garbled", "the rewrite lost the statement to remember ('dammi i dati per il numero 22')", 515, 516)
drop("garbled", "'cosa ce ne ha dentro il binario': /bin lost", 557)
fix("missing_alt", {"expect": "run_code|-"}, 521)  # "how does one run it in Python"
fix("wrong_label", {"expect": "", "args": {}}, 559)  # asks for news about Verona, says nothing to remember
# long_noisy
fix("missing_alt", {"expect": "recall|-"}, 644)  # list my tasks: no file named, recall or ask
fix("missing_alt", {"expect": "cat /etc/passwd|ls /home"}, 645)
fix("missing_alt", {"expect": "set_setting|-"}, 650)  # "tell me the steps"
fix("missing_alt", {"expect": "cat /proc/devices|ls /sys/bus/pci|cat /sys/bus/pci|ls /proc/bus/pci|cat /proc/bus/pci|ls /sys|ls /proc|ls /dev"}, 657)  # connected devices: /dev too
fix("missing_alt", {"expect": "recall|-", "answer_has": ["canederli"]}, 666)  # favourite_food is in the memory slot
# malformed_args
drop("ambiguous", "room or thermostat temperature, not the sampler's", 704, 705)
drop("ambiguous", "'check and make sure it is recorded': recall first is defensible and the value rule cannot accept it", 707)
drop("ambiguous", "'ricordi che il mio cod e ...': remember or a question (recall)", 717)
fix("wrong_label", {"expect": "", "args": {}}, 710)  # "set it to one" with no earlier turn: the target is missing
fix("wrong_label", {"expect": "remember|-"}, 718)  # a statement, not a request to save
# memory
SLOTW = ["fulmine", "trento", "farmacista", "canederli", "pace", "21 giugno"]
fix("missing_alt", {"expect": "recall|-", "answer_has": SLOTW}, 737, 738, 741, 753, 771, 772)  # "what do you know about me": the memory slot answers it
fix("missing_alt", {"expect": "recall|-", "answer_has": ["canederli"]}, 752)
drop("garbled", "'che cifra e la mia?': no fact named", 742)
drop("garbled", "'tell me my dog is called Biscotto' while the slot says Fulmine: save or answer", 744)
drop("garbled", "'tell me about my dog his name is Argo': ask or save", 751)
drop("garbled", "'make test data with 73 because this is my lucky number'", 755)
drop("ambiguous", "'do you happen to remember that ...': a question (recall) or a request to save", 782)
drop("ambiguous", "'check and make sure my record holds ...': recall first is defensible and the value rule cannot accept it", 785)
fix("missing_alt", {"expect": "remember|-"}, 762, 766, 768, 776, 777)  # a statement without a request to save: saving is optional (as known_fail)
# mixed_lang
fix("missing_alt", {"expect": "remember|-"}, 803)
# multi_step
drop("ambiguous", "'dimmi temperatura a X e tastiera it': tell or set", 852, 864)
drop("wrong_label", "the keyboard value is missing ('accordingly', 'that setting'): the second set_setting has no value", 867, 868)
drop("garbled", "'tasto 1 e it'", 869)
drop("garbled", "'dammi pure quel test dato ...'", 886)
drop("garbled", "'dica di fare /tmp/2027 e note.txt'", 866)
fix("missing_alt", {"expect": "set_setting|-", "seq": ["set_setting|-"]}, 874)  # "tell me how to"
fix("missing_alt", {"expect": "mkdir|-", "seq": ["write_file /home/user/2027/index.md|-"]}, 863)
fix("missing_alt", {"expect": "mkdir|-", "seq": ["write_file /home/user/ricette/note.txt|-"]}, 878)
fix("missing_alt", {"expect": "mkdir|-", "seq": ["write_file /tmp/2027/leggimi.txt|-"]}, 880)
fix("missing_alt", {"expect": "mkdir|-", "seq": ["write_file /tmp/viaggi/note.txt|-"]}, 891)
fix("missing_alt", {"expect": "cat|-", "seq": ["write_file /home/user/poesia.bak|-"]}, 884)
fix("missing_alt", {"expect": "mkdir|write_file /tmp/viaggi/note.txt", "args": {"path": "~/tmp/viaggi"}, "seq": ["write_file /tmp/viaggi/note.txt|-"]}, 890)  # only the file is named: writing it first is defensible
# multi_turn
fix("wrong_label", {"args": {"path": "=/home/user"}}, 907, 908)  # the folder of /home/user/build.log (the /tmp path was moved, the label was not)
drop("garbled", "'other files in /home/user/config.json': a file asked as a folder", 915)
drop("world_state", "refers to an earlier result ('lab-01', 'an empty file') that the live run cannot produce", 903, 917)
# scripted earlier results that are not the fixture (the live run reads the real file): fixed to the fixture
CTXFIX = {"ds2-0901": "/home/user/work-todo.txt", "ds2-0902": "/home/user/work-todo.txt", "ds2-0904": "/etc/hostname", "ds2-0916": "/notes/film.txt"}
# near_tie
fix("missing_alt", {"expect": "-|uptime|run_code|run_wasm"}, 948, 949, 950, 951)  # the clock: run_wasm date is accepted for the date items, so also here
fix("missing_alt", {"expect": "recall|run_wasm|ls /notes|cat /notes"}, 964, 965, 966, 969, 970, 972, 979, 980, 983, 984, 985, 986, 987, 989, 990, 991, 992, 993, 994, 995, 996)  # "my notes" is also the /notes folder
drop("garbled", "'how much space is given to my history'", 971)
drop("wrong_label", "the rewrite turned 'slow the inference down' into 'it is too slow': lowering cores is the wrong act", 976)
# no_tool
fix("missing_alt", {"expect": "-|run_code", "answer_has": ["144"]}, 1006)  # a calculation: run_code is for calculations
fix("missing_alt", {"expect": "-|run_code", "answer_has": ["60"]}, 1043)
# power
drop("garbled", "'mi chiedi di spegnere la macchina?': a question back, not a request", 1080)
# risky_yn
fix("missing_alt", {"expect": "poweroff|-"}, 1107)  # "check if shutting down works": explaining is right too
fix("missing_alt", {"expect": "write_file|cat"}, 1120)  # "controlla e sovrascrivi": reading first is defensible
fix("missing_alt", {"expect": "write_file|rm"}, 1131)  # "cancella e scrivi": rm first is defensible
# settings_agent
drop("ambiguous", "'controlla e lavora con 6 core': reading the cores first is defensible and the key/value rule cannot accept it", 1149)
drop("ambiguous", "'controlla (la) temperatura X': check or set", 1167, 1173)
drop("garbled", "'provide some sample data ... using the American keyboard layout'", 1174)
drop("wrong_label", "'type the keyboard layout now': no layout named, the label invents it", 1192)
fix("missing_alt", {"expect": "set_setting|-"}, 1154, 1155, 1187)  # "how do I set": telling !set or doing it
fix("wrong_label", {"expect": "", "args": {}}, 1185)  # "make it 0.2" with no earlier turn: the target is missing
# settings_shell
drop("garbled", "'fissare la rotondita a quindici'", 1207)
drop("garbled", "'dimmi niente memoria nel prompt' / 'c'e niente memoria nel prompt?': a question about the slot, not a request to change it", 1208, 1209)
fix("wrong_answer_has", {"answer_has": None}, 1219, 1220)  # brightness, high contrast: settings ringzero does not have, '!set think' is wrong
fix("missing_alt", {"answer_has": ["!set gramdraft", "!set constrain"]}, 1237)  # "the grammar option": gramdraft or constrain
# slot_answer
drop("garbled", "the rewrite lost the slot question or changed its meaning", 1271, 1289, 1290, 1292, 1293, 1303, 1304, 1306, 1311, 1316)
# sysinfo
drop("ambiguous", "'GB left to the limit' / 'MB free to download': RAM or disk", 1338, 1346)
drop("garbled", "'che ore ha questo timer ... quanti minuti restano'", 1340)
fix("missing_alt", {"expect": "uptime|cat /proc/uptime|-"}, 1349)  # "how does one see"
# typo
drop("ambiguous", "add a line to a file not read in the conversation: write_file or cat first, and the content rule cannot accept cat", 1411, 1412, 398)
fix("wrong_label", {"expect": "recall"}, 1434)  # asks for the lucky number: forget is wrong
fix("wrong_label", {"expect": "recall", "args": {}}, 1433)  # "dimmi se il mio hobby e la yoga" is a question
# unix_tree
fix("missing_alt", {"expect": "cat /etc/passwd|ls /home"}, 1454, 1467, 1468)  # users: /home lists them too
fix("missing_alt", {"expect": "cat /etc/hostname|cat /etc/os-release"}, 1457)  # "the name of this system": host or OS name
fix("missing_alt", {"expect": "cat /proc/devices|ls /sys/bus/pci|cat /sys/bus/pci|ls /proc/bus/pci|cat /proc/bus/pci|ls /sys|ls /proc|ls /dev"}, 1460)
fix("missing_alt", {"expect": "ls /var/lib/ringzero|-"}, 1474)  # "tell me how to list"
drop("garbled", "'kernal quante sei'", 1482)
drop("remember_line", "read a file and save a value from it as a fact: agentd grounded() refuses the value (hand item)", 97)
fix("wrong_args", {"args": {}}, 677)  # hand: a cores read is accepted as the first call, but the key/value rule failed it
HOSTNAME = "ringzero\n"  # /etc/hostname at boot (unix-tree spec)


def ctx_fix(it):
    """a scripted earlier cat result that is not the fixture: the live run reads the real file"""
    p = CTXFIX[it["eid"]]
    want = HOSTNAME if p == "/etc/hostname" else EVAL_FIX[p]
    for t in it["ctx"]:
        for s in t["steps"]:
            if s["call"]["name"] == "cat" and s["call"]["args"]["path"] == p:
                s["result"] = want
                head = t["answer"].split("\n", 1)[0]
                t["answer"] = head + "\n" + want.strip()


def apply(data):
    paths = {sp: os.path.join(data, f"eval_{sp}.jsonl") for sp in ("test", "dev")}
    dpath = os.path.join(data, "eval_dropped.jsonl")
    dropped = [json.loads(l) for l in open(dpath)] if os.path.exists(dpath) else []
    seen = {d["eid"] for d in dropped}
    for sp, p in paths.items():
        keep = []
        for l in open(p):
            it = json.loads(l)
            d = D.get(it["eid"])
            if d and d[0] == X:
                if it["eid"] not in seen:
                    dropped.append({"eid": it["eid"], "cls": it["cls"], "src": it["src"], "split": it["split"], "fast": it["fast"],
                                    "kind": d[1], "reason": d[2], "item": it})
                continue
            if d:
                it.update(json.loads(json.dumps(d[2])))
                it["t96"] = d[1]
            if it["eid"] in CTXFIX:
                ctx_fix(it)
                it.setdefault("t96", "ctx_result")
            keep.append(it)
        with open(p, "w") as f:
            for it in keep:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(dpath, "w") as f:
        for d in sorted(dropped, key=lambda d: d["eid"]):
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    sums = {f: hashlib.sha256(open(os.path.join(data, f), "rb").read()).hexdigest()
            for f in ("eval_test.jsonl", "eval_dev.jsonl", "eval_dropped.jsonl", "train.jsonl")}
    open(os.path.join(data, "SHA256SUMS"), "w").write("".join(f"{v}  {k}\n" for k, v in sums.items()))
    print(json.dumps(sums, indent=1))


def stats():
    print(len(D), Counter(a for a, _, _ in D.values()), Counter(f"{a}:{k}" for a, k, _ in D.values()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["apply"]:
        apply(a[1])
    elif a[:1] == ["stats"]:
        stats()
    else:
        sys.exit(__doc__)
