#!/usr/bin/env python3
"""T95: contamination check between TRAIN, EVAL and tools/tooleval300.py (all 382 items, held-out included), no model.

  contam.py DATA_DIR      report on DATA_DIR/train.jsonl, eval_test.jsonl, eval_dev.jsonl; exit 1 on any hard leak

Hard leaks (any one fails; build.py drops the leaking TRAIN record, or the EVAL item that leaks into tooleval300):
  exact    a user message equals an eval / tooleval300 message (lowercased, words only)
  6gram    a user message shares a word 6-gram with one
  path     a TRAIN text (user messages, call arguments, memory slot) names a user file or folder of the other side
           (paths outside /proc /sys /etc /dev /bin /lib /demo /var/lib/ringzero, which every side shares as the OS)
  entity   a TRAIN text uses a name, place or brand of the other side (capitalized words that are not sentence-initial,
           minus the generic ones of tools/embft/check_disjoint.GENERIC and the OS words below), or a persona value
EVAL against tooleval300: exact and 6gram (EVAL has its own fixture files). Reported, not failing: the share of TRAIN
messages that share a word 4-gram with an EVAL message (short frames such as "the last 5 lines of" are expected)."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "embft"))
sys.path.insert(0, os.path.dirname(HERE))
from check_disjoint import GENERIC, grams, words  # noqa: E402
from world import EVAL_FIX, EVAL_PERSONA  # noqa: E402
import tooleval300  # noqa: E402

OS_WORDS = set("""Python Linux Unix Ringzero RAM CPU CPUs MicroPython JSON CSV PCI USB OS AI LLM Qwen MiB GiB GB MB KB kB IT EN US UK
Wi Fi WiFi Bluetooth Lua QuickJS Rust Vim Ok OK Ciao Grazie Thanks Please Hey Hi Sure Yes No Si Sì Va Bene Allora Comunque
Lunedì Martedì Mercoledì Giovedì Venerdì Sabato Domenica Gennaio Febbraio Marzo Aprile Maggio Giugno Luglio Agosto Settembre Ottobre
Novembre Dicembre Q1 Q2 Q3 Q4 E04 FAT32 FAT Fat32 FATFS UART Radeon Ryzen AMD Intel Xeon EPYC Core Mona Lisa Gioconda Hamlet Dante
Canada Portugal Portogallo Italia Italy English Italian Inglese Italiano Francese French American Americana""".split())
SYS = re.compile(r"^/(proc|sys|etc|dev|bin|lib|demo|var/lib/ringzero)(/|$)")
PATH = re.compile(r"(?<![\w/])/[\w.\-àèéìòù]+(?:/[\w.\-àèéìòù]+)*")  # no spaces: fixture paths with spaces are listed whole


def norm(s):
    return " ".join(words(s))


def caps(t):
    return {m.group() for m in re.finditer(r"(?<![.?!:]\s)(?<!^)(?<![\"'(])\b[A-ZÀ-Ý][\w'À-ÿ]+\b", t)} - GENERIC - OS_WORDS


def user_paths(t):
    return {p.rstrip(".,;:") for p in PATH.findall(t) if not SYS.match(p) and p.count("/") >= 2 or p in ("/notes", "/tmp", "/home")} - {"/notes", "/tmp", "/home", "/home/user"}


def rec_texts(x):
    """Every text of a TRAIN record a leak can hide in."""
    out = [t["user"] for t in x["conv"]["turns"]] + (x["conv"]["slot"] or [])
    for t in x["conv"]["turns"]:
        for s in t["steps"]:
            out += [str(v) for v in s["call"]["args"].values()]
        if t.get("answer"):
            out.append(t["answer"])
    return out


class Side:
    def __init__(self, texts, paths=(), entities=()):
        self.qn = {norm(t) for t in texts}
        self.q6 = set().union(*(grams(t, 6) for t in texts)) if texts else set()
        self.q4 = set().union(*(grams(t, 4) for t in texts)) if texts else set()
        self.paths = set(paths) | set().union(*(user_paths(t) for t in texts))
        self.ents = set(entities) | set().union(*(caps(t) for t in texts))

    def leak(self, t):
        if norm(t) in self.qn:
            return "exact"
        if grams(t, 6) & self.q6:
            return "6gram"
        return None

    def leak_rec(self, x):
        users = [t["user"] for t in x["conv"]["turns"]]
        for u in users:
            why = self.leak(u)
            if why:
                return why
        allt = "\n".join(rec_texts(x))
        if any(re.search(re.escape(p) + r"(?![\w.\-])", allt) for p in self.paths):
            return "path"
        if caps(" " + allt.replace("\n", " ; ")) & self.ents or any(
                re.search(r"\b" + re.escape(e) + r"\b", allt) for e in self.ents if " " in e or not e[:1].isupper()):
            return "entity"
        return None


class EvalSide(Side):
    def __init__(self, texts, extra_entities=()):
        super().__init__(texts, paths=[p.rstrip("/") for p in EVAL_FIX], entities=extra_entities)

    def leak(self, x):  # a TRAIN record against EVAL
        return Side.leak_rec(self, x) if isinstance(x, dict) else Side.leak(self, x)


def eval_entities():
    """Names and places of the eval fixtures and persona (the persona values are in every eval memory slot)."""
    e = set()
    for c in EVAL_FIX.values():
        if c:
            e |= {w for w in re.findall(r"\b[A-ZÀ-Ý][\w'À-ÿ]+\b", c)} - GENERIC - OS_WORDS
    for _, v in EVAL_PERSONA:
        e |= {w for w in re.findall(r"\b[A-ZÀ-Ý][\w'À-ÿ]+\b", v)} - GENERIC - OS_WORDS
        if not v[:1].isupper() and len(v) > 4:
            e.add(v)  # farmacista, canederli, 21 giugno: matched as whole words below
    return e


def T300():
    its = tooleval300.items()
    texts = [i["text"] for i in its]
    paths = set(tooleval300.FIXTURES) | {p.rstrip("/") for t in texts for p in user_paths(t)}
    ents = set().union(*(caps(t) for t in texts)) | {w for c in tooleval300.FIXTURES.values() for w in caps(" " + c)}
    return Side(texts, paths, ents)


def main(d):
    load = lambda f: [json.loads(l) for l in open(os.path.join(d, f))]
    ev = load("eval_test.jsonl") + load("eval_dev.jsonl")
    tr = load("train.jsonl")
    t3 = T300()
    es = EvalSide([c["text"] for c in ev] + [t["user"] for c in ev for t in c["ctx"]], extra_entities=eval_entities())
    bad = {"train_vs_eval": {}, "train_vs_t300": {}, "eval_vs_t300": {}}
    for x in tr:
        for side, s in (("train_vs_eval", es), ("train_vs_t300", t3)):
            why = s.leak_rec(x)
            if why:
                bad[side].setdefault(why, []).append(x["id"])
    for c in ev:
        why = t3.leak(c["text"]) or next((t3.leak(t["user"]) for t in c["ctx"] if t3.leak(t["user"])), None)
        if why:
            bad["eval_vs_t300"].setdefault(why, []).append(c["eid"])
    q4 = sum(any(grams(t["user"], 4) & es.q4 for t in x["conv"]["turns"]) for x in tr)
    rep = {"train": len(tr), "eval": len(ev), "t300": len(t3.qn), "hard_leaks": {k: {w: len(v) for w, v in b.items()} for k, b in bad.items()},
           "examples": {k: {w: v[:5] for w, v in b.items()} for k, b in bad.items()},
           "train_sharing_a_4gram_with_eval": q4, "eval_paths": len(es.paths), "eval_entities": len(es.ents), "t300_entities": len(t3.ents)}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    json.dump(rep, open(os.path.join(d, "contamination.json"), "w"), indent=1, ensure_ascii=False)
    sys.exit(1 if any(bad.values()) else 0)


if __name__ == "__main__":
    main(sys.argv[1])
