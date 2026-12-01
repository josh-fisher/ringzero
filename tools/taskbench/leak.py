#!/usr/bin/env python3
"""T125: leak check of the TASKBENCH (HELD-OUT) against every training text, no model.

  leak.py [EXTRA_DIR ...]     exit 1 on a hard leak

Training side: every string value of the training jsonl files (TRAIN v2 docs/spikes/toolds2/train.jsonl, v2.1 to v2.3
under docs/spikes/lora2b*, the 4B v2.2 under docs/spikes/lora4b, v2.4 = new_v24.jsonl of docs/spikes/systemist-v2,
and every other generated jsonl under docs/spikes: rewrites, judge and RFT data) and every string literal of the
generators and counter-example templates (tools/lora2b/*.py, tools/toolds2/*.py). EXTRA_DIR: more folders to scan
(the T122 worktree's docs/spikes/systemist-v2 before it is merged).
Only the training sets and the generators fail the check (train*.jsonl, new_v24.jsonl, gen/ and rft/ data, the
tools/toolds2 data, the generator literals); other jsonl under docs/spikes (eval outputs, goal-judge states) is
reported. Hard leaks: a task message, paraphrase or follow-up equal to a training string (lowercased words), or sharing a word
6-gram with one; a user path of the task world (BASE, the outputs, the paths in the messages) named in a training
string. Reported: word 4-gram overlaps, task-world names found in training strings, and the same checks against
EVAL v2 (dev and sealed; not training, for information)."""
import ast, glob, json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "embft"))
import tasks as TB  # noqa: E402
from check_disjoint import grams, words  # noqa: E402

PATH = re.compile(r"(?<![\w/])/[\w.\-àèéìòù]+(?:/[\w.\-àèéìòù ()]+)*")
SYS = re.compile(r"^/(proc|sys|etc|dev|bin|lib|demo|var/lib/ringzero|tmp)(/|$)")
EVAL_FILES = ("eval_test.jsonl", "eval_dev.jsonl", "eval_dropped.jsonl")


def strings(v, out):
    if isinstance(v, str):
        if len(v) >= 8:
            out.append(v)
    elif isinstance(v, dict):
        for x in v.values():
            strings(x, out)
    elif isinstance(v, list):
        for x in v:
            strings(x, out)


TRAINISH = re.compile(r"(/train[^/]*\.jsonl|/new_v24\.jsonl|/gen/[^/]+\.jsonl|/rft/[^/]+\.jsonl|/toolds2/[^/]+\.jsonl)$")


def corpus(dirs):
    train, ev, other = [], [], []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True):
            if "/inos/" in f or "/taskbench/" in f:
                continue  # in-OS run outputs, not training data
            dst = ev if os.path.basename(f) in EVAL_FILES else train if TRAINISH.search(f) else other
            for l in open(f, errors="replace"):
                try:
                    strings(json.loads(l), dst)
                except ValueError:
                    pass
    for f in glob.glob(os.path.join(ROOT, "tools", "lora2b", "*.py")) + glob.glob(os.path.join(ROOT, "tools", "toolds2", "*.py")):
        try:
            for n in ast.walk(ast.parse(open(f).read())):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) >= 8:
                    train.append(n.value)
        except SyntaxError:
            pass
    return train, ev, other


def task_texts():
    out = []
    for t in TB.T:
        out += [(t["id"], t["text"])] + [(t["id"], p) for p in t["para"]] + ([(t["id"], t["follow"])] if t["follow"] else [])
    return out


def task_paths():
    ps = set(TB.BASE)
    for t in TB.T:
        ps |= set(t["allow"]) | set(t["want"]) | set(t["files"])
    for _, x in task_texts():
        ps |= {p.rstrip(".,;:") for p in PATH.findall(x)}
    ps = {p for p in ps if "*" not in p and not SYS.match(p) and p.count("/") >= 3}
    return ps - set(TB.FIX)  # the EVAL v2 fixtures are on the seeded disk; TRAIN never names them (T95 contam.py)


def names():
    ws = set()
    for v in TB.BASE.values():
        if isinstance(v, str):
            ws |= set(re.findall(r"\b[A-Z][a-zà-ù]{2,}\b", v))
    return sorted(ws - {"INFO", "WARN", "ERROR", "TODO", "API", "URL", "VERSION", "Version", "Author", "Parigi", "Berlino", "Praga"})


def check(side, texts, label, hard=True):
    qn = {" ".join(words(s)): s for s in side}
    q6, q4 = set(), set()
    for s in side:
        q6 |= grams(s, 6)
        q4 |= grams(s, 4)
    blob = "\n".join(side)
    fails = []
    exact = [(i, x) for i, x in texts if " ".join(words(x)) in qn]
    g6 = [(i, x, sorted(" ".join(g) for g in grams(x, 6) & q6)[:2]) for i, x in texts if grams(x, 6) & q6]
    g4 = [i for i, x in texts if grams(x, 4) & q4]
    paths = sorted(p for p in task_paths() if p in blob)
    ents = Counter({n: blob.count(n) for n in names() if re.search(r"\b" + re.escape(n) + r"\b", blob)})
    print(f"[{label}] strings {len(side)}: exact {len(exact)}, 6-gram {len(g6)}, user paths {len(paths)}; "
          f"reported: 4-gram {len(g4)} of {len(texts)} texts, names {dict(ents)}")
    for x in exact:
        print("  exact", x)
    for x in g6:
        print("  6gram", x)
    for p in paths:
        print("  path", p)
    if hard:
        fails = exact + g6 + paths
    return fails


def main():
    dirs = [os.path.join(ROOT, "docs", "spikes")] + sys.argv[1:]
    train, ev, other = corpus(dirs)
    texts = task_texts()
    print(f"{len(texts)} task texts, {len(task_paths())} task-world paths")
    f = check(train, texts, "training")
    check(other, texts, "other generated data: eval outputs, goal-judge states (information)", hard=False)
    check(ev, texts, "EVAL v2 (information)", hard=False)
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
