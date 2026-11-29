#!/usr/bin/env python3
"""T95 stage 3: filters, dedup, caps, contamination check, splits and reports (no model).

  build.py assemble SEEDS_DIR REWRITES.jsonl OUT_DIR    eval candidates + train records; writes need_answer.jsonl and
                                                        judge_in.jsonl for stage 2b (prompts.py answers / judge)
  build.py final OUT_DIR ANSWERS.jsonl JUDGE.jsonl DATA_DIR
                                                        answers in, judge verdicts in, final selection, splits, data and
                                                        DATA_DIR/report.json + report.md
  build.py judge_no OUT_DIR JUDGE.jsonl                 the pass-1 no's for the blind second pass (prompts.py rejudge;
                                                        its output goes to OUT_DIR/rejudge_out.jsonl)
  build.py export TRAIN.jsonl OUT.jsonl                 the LoRA file: {"prompt", "completion"} in the exact in-OS text
  build.py samples DATA_DIR OUT.md                      30 eval and 30 train samples for a human

Filters on every model-written message (rewrites) and answer, in this order, counted in the report:
  format     numbering, quotes, meta talk ("here are", "ecco i messaggi"), more than 400 characters
  must       a must-keep token (path, value, file name) not kept verbatim: a corrupted fact
  lang       the language changed (function words, tools/embft/gen_data.lang_of): a translation
  flip       first person turned into second person about the user's things (your dog, il tuo cane): a perspective flip
  truncated  under 40% of the seed's words, or ending on a conjunction, preposition, colon or comma
  vague      ask_user rewrites that name a path or a number (no longer ambiguous)
  register   a style-shift register (fillers, SMS abbreviations, emoji): kept out of generated data, hand.py has them
  answers:   numbers not in the user text or the tool result (corrupted facts), wrong language, empty, a tool call
Then exact dedup (text + earlier turns + target), near-dup (MinHash char 4-grams, Jaccard >= 0.9, tools/embft/gen_data),
the 3% template cap (skeleton and 3-word prefix, tools/embft/quality.cap_templates), the call validator
(tools/toolds2/validate.py: grammar, schema, agent rules; a record whose target fails is dropped and counted) and
the contamination check (contam.py)."""
import hashlib, json, os, random, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "embft"))
sys.path.insert(0, os.path.dirname(HERE))
import fmt, validate as V, hand, contam  # noqa: E402
from gen_data import lang_of, minhash_dups, YOUR  # noqa: E402
import gen_data as GD  # noqa: E402
import quality as QL  # noqa: E402
from prompts import clean  # noqa: E402
import prompts as PR  # noqa: E402
from world import World, EVAL_PERSONA, EVAL_MOVED  # noqa: E402
import gen as G  # noqa: E402
from tooleval300 import accepts  # noqa: E402

BANNED = re.compile(r"\b(um+|uh+|uhm|ehm+|erm|cioè|cioe|tipo,|nn|cmq|xk[eé]|pls|plz|thx|grz|r u|x favore)\b|"
                    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]", re.I)
META = re.compile(r"^(here (are|is)|ecco (i|le|tre|3)|sure[,!]|certo[,!]|messag+e?|style|stile)\b|\b(message \d|messaggio \d)\b", re.I)
DANGLE = re.compile(r"(\b(e|ed|o|and|or|di|del|della|the|a|to|in|con|with|per|for)|[:,;])\s*$", re.I)
FIRST = re.compile(r"\b(i|i'm|my|me|io|mio|mia|miei|mie|mi)\b", re.I)


def words(s):
    return re.findall(r"\w+", s.lower())


def reject(seed, t):
    """Why a rewrite t of the seed case is dropped, or None."""
    if len(t) > 400 or META.search(t) or re.match(r"^\s*\d+[.)]", t) or t.startswith(("\"", "“", "'")):
        return "format"
    for m in seed["must"]:
        if m and m not in t:
            return "must"
    if seed["lang"] in ("it", "en") and lang_of(t, seed["lang"]) != seed["lang"]:
        return "lang"
    if seed["lang"] == "mix":  # code-switching must survive: function words of both languages
        w = re.findall(r"[\w'èé]+", t.lower())
        if not (set(w) & GD.IT_W and set(w) & GD.EN_W):
            return "lang"
    if FIRST.search(seed["text"]) and YOUR.search(t) and not YOUR.search(seed["text"]):
        return "flip"
    if len(words(t)) < 0.4 * len(words(seed["text"])) or DANGLE.search(t):
        return "truncated"
    if seed["cls"] == "ask_user" and re.search(r"/\w|\d", t):
        return "vague"
    if BANNED.search(t):
        return "register"
    return None


def args_unsat(c, t):
    """A '~contains' rule (not a path) that no word of the rewrite can satisfy: the rewrite lost the value (digits
    spelled out, a program not named). Checked in final, so the judged ids of assemble stay valid."""
    return any(rule[0] == "~" and k != "path" and not any(a in t.lower() for a in rule[1:].lower().split("|") if "(" not in a)
               for k, rule in c["args"].items())


def noise(t, r, must):
    """Rule noise on a raw seed: lowercase, no final punctuation, no accents, one typo outside the protected tokens."""
    if r.random() < 0.3 and not any(m != m.lower() for m in must):
        t = t.lower()
    if r.random() < 0.3:
        t = t.rstrip("?.!")
    if r.random() < 0.1 and not any(re.search(r"[àèéìòù]", m) for m in must):
        t = t.translate(str.maketrans("àèéìòù", "aeeiou"))
    if r.random() < 0.12:
        ws = t.split(" ")
        idx = [i for i, x in enumerate(ws) if len(x) > 4 and x.isalpha() and not any(x in m for m in must)]
        if idx:
            i = r.choice(idx)
            ws[i] = G.typo(ws[i], r)
            t = " ".join(ws)
    return t


def typos(t, r, must, k):
    ws = t.split(" ")
    idx = [i for i, x in enumerate(ws) if len(x) > 3 and x.isalpha() and not any(x in m for m in must)]
    for i in r.sample(idx, min(k, len(idx))):
        ws[i] = G.typo(ws[i], r)
    return " ".join(ws)


def first_call_ok(c):
    """The seed's own target first call satisfies its label (expect + args): a self-check of the generator."""
    st = c["target"]["steps"]
    if c["expect"] == "":
        return not st
    if not st:
        return "-" in c["expect"].split("|")
    s = st[0]["call"]
    return accepts(c["expect"], s["name"], s["args"]) and V.rules_ok(c["args"], s["args"])


def eval_paths_ok(c):
    """EVAL reads, lists and removes only what exists on the run's disk: the fixtures, their folders, the OS tree."""
    from world import EVAL_FIX
    fx = {p.rstrip("/") for p in EVAL_FIX} | {"/notes", "/home/user", "/tmp", "/notes/vecchie", "/home", "/"}
    ok = lambda p: p in fx or contam.SYS.match(p) is not None
    for a in c["args"].values() if c["expect"].split("|")[0] in ("cat", "rm", "ls") else []:
        if a.startswith("=") and not ok(a[1:]):
            return False
    for t in c["ctx"]:
        for s in t["steps"]:
            if s["call"]["name"] in ("cat", "rm", "ls") and not ok(s["call"]["args"].get("path", "")):
                return False
    return True


def strip_private(a):
    return {k: v for k, v in a.items() if not k.startswith("_")}


def conv_of(c, text, r, w):
    """TRAIN: the conversations a case turns into, one per trained target (kind, conv)."""
    ctx = [dict(t, steps=[dict(s, call={"name": s["call"]["name"], "args": strip_private(s["call"]["args"])}) for s in t["steps"]]) for t in c["ctx"]]
    slot = c["slot"]
    if slot is None and r.random() < 0.6:
        slot = [f"{k}: {v}" for k, v in r.sample(TRAIN_FACTS(w, r), r.randint(2, 6))]
    st = [dict(s, call={"name": s["call"]["name"], "args": strip_private(s["call"]["args"])}) for s in c["target"]["steps"]]
    out = []
    base = {"slot": slot, "turns": ctx}
    if c["target"].get("conf_declined"):  # [confidence] no: the result goes back, the model answers
        out.append(("conf_declined", dict(base, turns=ctx + [{"user": text, "steps": [st[0]], "answer": c["target"]["answer"]}])))
        return out
    if st:
        out.append(("call", dict(base, turns=ctx + [{"user": text, "steps": [dict(st[0], result=None)], "answer": None}])))
        for i in range(1, len(st)):  # chained / multi-step: the next call after the earlier results
            out.append(("next_call", dict(base, turns=ctx + [{"user": text, "steps": st[:i] + [dict(st[i], result=None)], "answer": None}])))
        if c["target"].get("need_answer"):
            out.append(("final_answer", dict(base, turns=ctx + [{"user": text, "steps": st, "answer": None}])))
    elif c["target"]["answer"] is not None:
        out.append(("answer", dict(base, turns=ctx + [{"user": text, "steps": [], "answer": c["target"]["answer"]}])))
    elif c["target"].get("need_answer"):
        out.append(("answer", dict(base, turns=ctx + [{"user": text, "steps": [], "answer": None}])))
    return out


_FACTS = {}


def TRAIN_FACTS(w, r):
    """A train persona per call: names and values from the train half only."""
    return [("user_name", r.choice(w.names)), ("dog_name", r.choice(w.pets)), ("city", r.choice(w.cities)), ("job", r.choice(w.jobs)[0]),
            ("favourite_food", r.choice(w.foods)[0]), ("hobby", r.choice(w.hobbies)[0]), ("sister_name", r.choice(w.names)),
            ("lucky_number", str(r.randint(2, 99)))]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def assemble(seeds_dir, rw_path, out):
    r = random.Random(17)
    os.makedirs(out, exist_ok=True)
    remap = lambda s: [s := s.replace(a, b) for a, b in EVAL_MOVED.items()][-1]  # /tmp is emptied at boot: no fixture there
    ev = [json.loads(remap(json.dumps(c, ensure_ascii=False))) for f in ("eval_seeds.jsonl", "eval_seeds_extra.jsonl")
          if os.path.exists(os.path.join(seeds_dir, f)) for c in load(os.path.join(seeds_dir, f))]
    tr = [c for f in ("train_seeds.jsonl", "train_seeds_extra.jsonl") if os.path.exists(os.path.join(seeds_dir, f))
          for c in load(os.path.join(seeds_dir, f))]
    RW = {}
    noq = []
    for x in load(rw_path):
        if x["id"].startswith("noq:"):
            noq += [(clean(l), x["id"].split(":")[2]) for l in x["out"].splitlines() if clean(l)]
        else:
            RW[x["id"][3:]] = [remap(clean(l)) if x["id"].startswith("rw:e") else clean(l) for l in x["out"].splitlines() if clean(l)][:4]
    st = Counter()
    # ---- EVAL candidates: rewrites (kept by the filters) and the raw seed with rule noise ----
    cands = []
    for c in ev:
        if not first_call_ok(c):
            st["eval_seed_label_selfcheck_fail"] += 1
            continue
        if not eval_paths_ok(c):
            st["eval_seed_not_on_disk"] += 1
            continue
        st["eval_seed_target_calls_checked"] += len(c["target"]["steps"][:1])
        if c["target"]["steps"] and V.check_call(c["target"]["steps"][0]["call"]["name"], strip_private(c["target"]["steps"][0]["call"]["args"]),
                                                 " ".join([t["user"] for t in c["ctx"]] + [c["text"]])):
            st["eval_seed_target_invalid"] += 1  # the label's own canonical call would fail in ringzero
            continue
        for t in RW.get(c["id"], []):
            why = reject(c, t)
            st[f"rewrite_{why or 'kept'}"] += 1
            if not why:
                if c["cls"] == "typo":  # the rewrite usually fixes the seed's typos: put one or two back
                    t = typos(t, r, c["must"], r.choice((1, 2)))
                elif r.random() < 0.25:
                    t = noise(t, r, c["must"])
                cands.append(dict(c, text=t, src="llm", style="rewrite", seed=c["id"], id=f"{c['id']}.{len(cands)}"))
        cands.append(dict(c, text=noise(c["text"], r, c["must"]), src="rule", style="rule", seed=c["id"], id=f"{c['id']}.{len(cands)}"))
    # no-tool questions written by the model join the eval pool and the train pool, by alternation
    nq_ev, nq_tr = [], []
    for i, (q, lang) in enumerate(dict.fromkeys(noq)):
        if len(q) > 300 or META.search(q) or BANNED.search(q) or lang_of(q, lang) != lang or len(words(q)) < 2:
            st["noq_dropped"] += 1
            continue
        (nq_ev if i % 4 == 0 else nq_tr).append(G.case("no_tool", lang, q, "", {}, src="llm", style="noq",
                                                       target={"steps": [], "answer": None, "need_answer": True}))
    cands += [dict(c, id=f"q{i:04d}") for i, c in enumerate(nq_ev)]
    # pre-select per class (judged next): model rewrites first, at most 2 per seed, at most a fifth rule seeds
    by = {}
    for c in cands:
        by.setdefault(c["cls"], []).append(c)
    cands = []
    for cls, cs in sorted(by.items()):
        r.shuffle(cs)
        cs.sort(key=lambda c: c["src"] == "rule")
        per_seed, n_rule, pick = Counter(), 0, []
        for c in cs:
            if len(pick) >= PRESELECT or per_seed[c.get("seed", c["id"])] >= 2 or (c["src"] == "rule" and n_rule >= PRESELECT // RULE_DIV.get(cls, 5)):
                continue
            per_seed[c.get("seed", c["id"])] += 1
            n_rule += c["src"] == "rule"
            pick.append(c)
        cands += pick
    for c in cands:
        c["slot"] = c.get("slot") or [f"{k}: {v}" for k, v in EVAL_PERSONA]
    with open(os.path.join(out, "eval_cands.jsonl"), "w") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    # ---- TRAIN records ----
    w = World("train", 8)
    recs = []
    for c in tr + [dict(c, id=f"t_q{i:05d}") for i, c in enumerate(nq_tr)]:
        if not first_call_ok(c):
            st["train_seed_label_selfcheck_fail"] += 1
            continue
        texts = [(noise(c["text"], r, c["must"]), "rule")]
        for t in RW.get(c["id"], []):
            why = reject(c, t)
            st[f"rewrite_{why or 'kept'}"] += 1
            if not why:
                texts.append((t, "llm"))
        for j, (t, src) in enumerate(texts):
            for kind, conv in conv_of(c, t, r, w):
                recs.append({"id": f"{c['id']}.{j}.{kind}", "cls": c["cls"], "kind": kind, "lang": c["lang"], "src": "llm" if c.get("src") == "llm" else src,
                             "q": t, "conv": conv, "expect": c["expect"], "args": c["args"]})
    need = [x for x in recs if x["conv"]["turns"][-1]["answer"] is None and x["kind"] in ("answer", "final_answer")]
    with open(os.path.join(out, "train_cands.jsonl"), "w") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "need_answer.jsonl"), "w") as f:
        for x in need:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # judge input: every eval candidate with a model-written or rule text, hand items, and a train sample (call kinds)
    hs = hand.items()
    jt = [x for x in recs if x["kind"] in ("call", "answer")]
    r.shuffle(jt)
    with open(os.path.join(out, "judge_in.jsonl"), "w") as f:
        for c in cands + hs:
            f.write(json.dumps({k: c[k] for k in ("id", "cls", "text", "expect", "args", "ctx")}, ensure_ascii=False) + "\n")
        for x in jt[:400]:
            last = x["conv"]["turns"][-1]
            f.write(json.dumps({"id": x["id"], "cls": x["cls"], "text": last["user"], "expect": x["expect"], "args": x["args"],
                                "ctx": x["conv"]["turns"][:-1]}, ensure_ascii=False) + "\n")
    st.update({"eval_cands": len(cands), "train_records": len(recs), "need_answer": len(need), "judge_rows": len(cands) + len(hs) + min(400, len(jt))})
    json.dump(st, open(os.path.join(out, "assemble.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


RULE_DIV = {"multi_turn": 2, "power": 2, "mixed_lang": 2, "correction": 2}  # thin classes: up to half rule seeds (the extra seeds were not rewritten)
PRESELECT = 68  # eval candidates per class sent to the judge (about 48 are kept per class)
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def answer_bad(x, a):
    """Why a model-written answer is dropped, or None."""
    a = a.strip()
    if not a or "<tool_call>" in a or "<function=" in a or len(a) > 700:
        return "empty_or_call"
    if re.search(r"^#|\*\*", a, re.M):
        return "markdown"
    last = x["conv"]["turns"][-1]
    lang = x["lang"] if x["lang"] in ("it", "en") else None
    if lang and lang_of(a, lang) != lang:
        return "lang"
    src = last["user"] + " " + " ".join(s["result"] or "" for s in last["steps"])
    nums = {n.replace(",", ".") for n in NUM.findall(src)}
    have = {n.replace(",", ".") for n in NUM.findall(a)}
    if last["steps"]:
        conv = set()
        for n in nums:  # kB values may be given in MB or GB, seconds in minutes or hours: accept the rounded forms
            try:
                v = float(n)
            except ValueError:
                continue
            for d in (1, 1024, 1024 * 1024, 1000, 1e6, 60, 3600, 2048):
                for nd in (0, 1, 2):
                    conv.add(f"{round(v / d, nd):g}")
        bad = [n for n in have if n not in nums and f"{float(n):g}" not in conv]
        if bad:
            return "number"
    return None


def judge_verdicts(path):
    J = {}
    for x in load(path):
        ids = x["id"][3:].split(",")
        v = {int(m.group(1)) - 1: m.group(2).lower() == "yes" for m in re.finditer(r"(?m)^\D{0,12}(\d+)\D{0,6}\b(yes|no)\b", x["out"], re.I)}
        for i, k in enumerate(ids):
            if i in v:
                J[k] = v[i]
    return J


def judge_no(out, judge_path):
    """The items of judge_in.jsonl that pass 1 said no to (input of prompts.py rejudge)."""
    J = judge_verdicts(judge_path)
    n = 0
    with open(os.path.join(out, "judge_no.jsonl"), "w") as f:
        for x in load(os.path.join(out, "judge_in.jsonl")):
            if J.get(x["id"]) is False:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
                n += 1
    print(f"{len(J)} judged, {n} no -> judge_no.jsonl")


def final(out, ans_path, judge_path, data):
    r = random.Random(23)
    os.makedirs(data, exist_ok=True)
    st = Counter(json.load(open(os.path.join(out, "assemble.json"))))
    # ---- judge verdicts: pass 1 (yes / no on the label), pass 2 on the no's (the judge predicts the action blind) ----
    J1 = judge_verdicts(judge_path)
    J2 = {}
    rj = os.path.join(out, "rejudge_out.jsonl")
    if os.path.exists(rj):
        rows = {r["id"]: r for r in load(os.path.join(out, "judge_no.jsonl"))}
        for x in load(rj):
            k = x["id"][3:]
            if k in rows:
                v = PR.rejudge_ok(rows[k], x["out"])
                if v is not None:
                    J2[k] = v
    J = {k: v or J2.get(k, False) for k, v in J1.items()}
    st["judge_pass1_yes"], st["judge_pass1_no"] = sum(J1.values()), sum(not v for v in J1.values())
    st["judge_pass2_judged"], st["judge_pass2_agree"] = len(J2), sum(J2.values())
    # ---- EVAL ----
    cands = load(os.path.join(out, "eval_cands.jsonl"))
    hs = hand.items()
    for h in hs:
        h["lang"] = lang_of(h["text"], "it")
        h["slot"] = [f"{k}: {v}" for k, v in EVAL_PERSONA]
    t3 = contam.T300()
    rows = []
    for c in cands:
        if c["src"] == "llm" and args_unsat(c, c["text"]):
            st["eval_rewrite_lost_value"] += 1
            continue
        c["judge"] = J.get(c["id"])
        why = t3.leak(c["text"]) or next((t3.leak(t["user"]) for t in c["ctx"] if t3.leak(t["user"])), None)
        if why:
            st[f"eval_dropped_t300_{why}"] += 1
            continue
        rows.append(c)
    # exact and near duplicates inside EVAL (texts in the same class)
    seen, keep = set(), []
    for c in rows:
        k = (" ".join(words(c["text"])), json.dumps(c["ctx"], sort_keys=True))
        if k in seen:
            st["eval_exact_dup"] += 1
            continue
        seen.add(k)
        keep.append(c)
    dup = minhash_dups([c["text"] for c in keep], thr=0.9)
    st["eval_near_dup"] += len(dup)
    keep = [c for i, c in enumerate(keep) if i not in dup]
    # per class: the judged-yes first, model rewrites and rule seeds mixed, about 48 generated + the hand items
    by = {}
    for c in keep:
        by.setdefault(c["cls"], []).append(c)
    EV = []
    target = 51
    for cls, cs in sorted(by.items()):
        r.shuffle(cs)
        cs.sort(key=lambda c: (c["judge"] is False, c["src"] == "rule"))
        pick, per_seed, n_rule = [], Counter(), 0
        for c in cs:
            if len(pick) >= target:
                break
            if per_seed[c.get("seed", c["id"])] >= 2 or c["judge"] is False or (c["src"] == "rule" and n_rule >= target // RULE_DIV.get(cls, 5)):
                continue
            n_rule += c["src"] == "rule"
            per_seed[c.get("seed", c["id"])] += 1
            pick.append(c)
        st[f"eval_judge_no_dropped_{cls}"] = sum(c["judge"] is False for c in cs)
        EV += pick
    for h in hs:
        h["judge"] = J.get(h["id"])
        why = t3.leak(h["text"]) or next((t3.leak(t["user"]) for t in h["ctx"] if t3.leak(t["user"])), None)
        if why:
            st["hand_t300_" + why] += 1
            continue
        EV.append(h)
    EV = QL.cap_templates([dict(c, q=c["text"]) for c in EV], 0.03, st)
    # ---- TRAIN ----
    A = {x["id"][4:]: x["out"].strip() for x in load(ans_path)} if os.path.exists(ans_path) else {}
    recs = load(os.path.join(out, "train_cands.jsonl"))
    TR = []
    for x in recs:
        last = x["conv"]["turns"][-1]
        if last["answer"] is None and x["kind"] in ("answer", "final_answer"):
            a = A.get(x["id"])
            why = "missing" if a is None else answer_bad(x, a)
            st[f"answer_{why or 'kept'}"] += 1
            if why:
                continue
            last["answer"] = a
        bad = V.check_record(x)
        if bad:
            st["train_invalid_call_dropped"] += 1
            st["invalid_" + bad[0][1].split(":")[0]] += 1
            continue
        if x["src"] == "llm" and x["kind"] == "call" and args_unsat(x, x["q"]):
            st["train_rewrite_lost_value"] += 1
            continue
        if x["src"] == "llm" and J.get(x["id"]) is False:
            st["train_judge_no_dropped"] += 1
            continue
        TR.append(x)
    ev_side = contam.EvalSide([c["text"] for c in EV] + [t for c in EV for t in [u["user"] for u in c["ctx"]]], extra_entities=contam.eval_entities())
    keep = []
    for x in TR:
        why = ev_side.leak(x) or t3.leak_rec(x)
        if why:
            st[f"train_leak_{why}"] += 1
            continue
        keep.append(x)
    TR = keep
    seen, keep = set(), []
    for x in TR:
        k = json.dumps([x["kind"], x["conv"]["turns"], x["conv"]["slot"] is not None], sort_keys=True, ensure_ascii=False)
        if k in seen:
            st["train_exact_dup"] += 1
            continue
        seen.add(k)
        keep.append(x)
    TR = keep
    dup = set()
    for kind in set(x["kind"] for x in TR):  # near duplicates of the user text, within a kind and a target tool
        grp = [i for i, x in enumerate(TR) if x["kind"] == kind]
        sub = {}
        for i in grp:
            sub.setdefault(tgt_name(TR[i]), []).append(i)
        for ids in sub.values():
            d = minhash_dups([TR[i]["q"] + " " + tgt_text(TR[i]) for i in ids], thr=0.9)
            dup |= {ids[j] for j in d}
    st["train_near_dup"] += len(dup)
    TR = [x for i, x in enumerate(TR) if i not in dup]
    TR = QL.cap_templates(TR, 0.03, st)
    # class balance: at most 900 per class (the hard classes are generated at the same rate as the easy ones)
    byc = {}
    for x in TR:
        byc.setdefault(x["cls"], []).append(x)
    TR = []
    for cls, xs in byc.items():
        r.shuffle(xs)
        if len(xs) > 900:
            st["train_class_cap_" + cls] = len(xs) - 900
        TR += xs[:900]
    r.shuffle(TR)
    # ---- EVAL splits: stratified, alternate test / dev inside each class (hand items spread the same way); fast in dev ----
    byc = {}
    for c in EV:
        byc.setdefault(c["cls"], []).append(c)
    for cls, cs in byc.items():
        r.shuffle(cs)
        cs.sort(key=lambda c: c["src"] == "hand")
        for i, c in enumerate(cs):
            c["split"] = "test" if i % 2 == 0 else "dev"
        dv = [c for c in cs if c["split"] == "dev"]
        nfast = round(400 * len(cs) / len(EV))
        for c in dv[:nfast]:
            c["fast"] = True
    n_fast = sum(bool(c.get("fast")) for c in EV)
    # fix the fast subset to 400 exactly by adding the next dev items of the largest classes
    if n_fast > 400:  # rounding: drop the surplus from the largest classes
        for cls in sorted(byc, key=lambda k: -len(byc[k]))[:n_fast - 400]:
            next(c for c in reversed(byc[cls]) if c.get("fast"))["fast"] = False
    if n_fast < 400:
        extra = [c for c in EV if c["split"] == "dev" and not c.get("fast")]
        for c in extra[:400 - n_fast]:
            c["fast"] = True
    ids = 0
    for c in sorted(EV, key=lambda c: (c["cls"], c["id"])):
        c["eid"] = f"ds2-{ids:04d}"
        ids += 1
    # ---- write ----
    fields = ("eid", "cls", "lang", "src", "style", "split", "fast", "text", "expect", "args", "seq", "answer_has", "ctx", "slot", "judge")
    for sp in ("test", "dev"):
        with open(os.path.join(data, f"eval_{sp}.jsonl"), "w") as f:
            for c in sorted((c for c in EV if c["split"] == sp), key=lambda c: c["eid"]):
                c["ctx"] = [dict(t, steps=[dict(s, call={"name": s["call"]["name"], "args": strip_private(s["call"]["args"])}) for s in t["steps"]]) for t in c["ctx"]]
                f.write(json.dumps({k: c.get(k) for k in fields}, ensure_ascii=False) + "\n")
    n_dev = sum(1 for c in EV if c["split"] == "dev")
    with open(os.path.join(data, "train.jsonl"), "w") as f:
        for x in TR:
            f.write(json.dumps({k: x[k] for k in ("id", "cls", "kind", "lang", "src", "conv")}, ensure_ascii=False) + "\n")
    rep = report(EV, TR, st, J)
    json.dump(rep, open(os.path.join(data, "report.json"), "w"), indent=1, ensure_ascii=False)
    report_md(rep, data)
    sums = {f: hashlib.sha256(open(os.path.join(data, f), "rb").read()).hexdigest() for f in ("eval_test.jsonl", "eval_dev.jsonl", "train.jsonl")}
    open(os.path.join(data, "SHA256SUMS"), "w").write("".join(f"{v}  {k}\n" for k, v in sums.items()))
    print(json.dumps({"eval": len(EV), "dev": n_dev, "fast": sum(bool(c.get("fast")) for c in EV), "train": len(TR), "sha256": sums}, indent=1))


def tgt_name(x):
    last = x["conv"]["turns"][-1]
    return last["steps"][-1]["call"]["name"] if last["steps"] and x["kind"] in ("call", "next_call") else x["kind"]


def tgt_text(x):
    last = x["conv"]["turns"][-1]
    if x["kind"] in ("call", "next_call"):
        return json.dumps(last["steps"][-1]["call"], ensure_ascii=False)
    return last["answer"] or ""


def report(EV, TR, st, J):
    def dist(texts, n):
        return round(QL.distinct(texts, n), 4)
    rep = {"counts": dict(st)}
    rep["eval"] = {"n": len(EV), "by_class": Counter(c["cls"] for c in EV), "by_split": Counter(c["split"] for c in EV),
                   "fast": sum(bool(c.get("fast")) for c in EV), "by_src": Counter(c["src"] for c in EV), "by_lang": Counter(c["lang"] for c in EV),
                   "hand_share": round(sum(c["src"] == "hand" for c in EV) / len(EV), 3),
                   "by_class_split": {k: dict(Counter(c["split"] for c in EV if c["cls"] == k)) for k in sorted({c["cls"] for c in EV})},
                   "multi_turn_items": sum(bool(c["ctx"]) for c in EV),
                   "fast_by_class": Counter(c["cls"] for c in EV if c.get("fast")), "hand_by_class": Counter(c["cls"] for c in EV if c["src"] == "hand")}
    rep["train"] = {"n": len(TR), "by_class": Counter(x["cls"] for x in TR), "by_kind": Counter(x["kind"] for x in TR),
                    "by_src": Counter(x["src"] for x in TR), "by_lang": Counter(x["lang"] for x in TR),
                    "by_target_tool": Counter(tgt_name(x) for x in TR), "with_slot": sum(x["conv"]["slot"] is not None for x in TR)}
    for name, xs in (("eval", [c["text"] for c in EV]), ("train", [x["q"] for x in TR])):
        rs = random.Random(7)
        s = rs.sample(xs, min(1400, len(xs)))
        sk = Counter(QL.skeleton(t) for t in xs)
        p3 = Counter(QL.prefix(t, 3) for t in xs)
        rep[name]["diversity"] = {"sample": len(s), "distinct1": dist(s, 1), "distinct2": dist(s, 2), "distinct3": dist(s, 3),
                                  "unique_texts": len({t.lower() for t in xs}), "distinct_skeletons": len(sk),
                                  "top_skeleton": [[k, v, round(100 * v / len(xs), 2)] for k, v in sk.most_common(3)],
                                  "top_prefix3": [[k, v, round(100 * v / len(xs), 2)] for k, v in p3.most_common(3)],
                                  "mean_words": round(sum(len(words(t)) for t in xs) / len(xs), 2)}
    ev_j = [c["judge"] for c in EV if c.get("judge") is not None]
    hj = [c["judge"] for c in EV if c["src"] == "hand" and c.get("judge") is not None]
    tj = [v for k, v in J.items() if "." in k and k.rsplit(".", 1)[1] in ("call", "answer")]  # TRAIN ids: SEED.N.KIND
    rep["judge"] = {"eval_final_judged": len(ev_j), "eval_final_yes": sum(ev_j), "hand_judged": len(hj), "hand_yes": sum(hj),
                    "all_judged": len(J), "all_yes": sum(J.values()), "train_judged": len(tj), "train_yes": sum(tj)}
    return rep


def report_md(rep, data):
    """The gate report as markdown tables (DATA_DIR/report.md)."""
    e, t, c = rep["eval"], rep["train"], rep["counts"]
    L = ["# Tool-call data v2: gate report (T95)", "", "Written by `tools/toolds2/build.py final`; the numbers of docs/research/TOOLDS2.md come from here.", "",
         "## EVAL by class", "", "| class | all | test | dev | fast | hand |", "|---|---:|---:|---:|---:|---:|"]
    for k in sorted(e["by_class"]):
        sp = e["by_class_split"][k]
        L.append(f"| {k} | {e['by_class'][k]} | {sp.get('test', 0)} | {sp.get('dev', 0)} | {e['fast_by_class'].get(k, 0)} | {e['hand_by_class'].get(k, 0)} |")
    L.append(f"| **all** | **{e['n']}** | **{e['by_split'].get('test', 0)}** | **{e['by_split'].get('dev', 0)}** | **{e['fast']}** | "
             f"**{sum(e['hand_by_class'].values())}** |")
    L += ["", f"Sources: {dict(e['by_src'])}; languages: {dict(e['by_lang'])}; items with earlier turns: {e['multi_turn_items']}.", "",
          "## TRAIN by class and kind", "", "| class | records |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in sorted(t["by_class"].items())] + [f"| **all** | **{t['n']}** |", ""]
    L += ["| kind | records |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in sorted(t["by_kind"].items())]
    L += ["", f"Sources: {dict(t['by_src'])}; languages: {dict(t['by_lang'])}; with a memory slot: {t['with_slot']}.",
          f"Target of the trained turn: {dict(sorted(t['by_target_tool'].items(), key=lambda x: -x[1]))}.", "", "## Diversity", "",
          "| metric | EVAL | TRAIN |", "|---|---|---|"]
    for k in ("sample", "distinct1", "distinct2", "distinct3", "unique_texts", "distinct_skeletons", "mean_words"):
        L.append(f"| {k} | {e['diversity'][k]} | {t['diversity'][k]} |")
    for k in ("top_skeleton", "top_prefix3"):
        L.append(f"| {k} | " + "; ".join(f"'{a}' {p}%" for a, _, p in e["diversity"][k]) + " | " + "; ".join(f"'{a}' {p}%" for a, _, p in t["diversity"][k]) + " |")
    L += ["", "## Filter and gate counts", "", "| counter | n |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in sorted(c.items())]
    L += ["", "## Label judge", "", "| | judged | yes |", "|---|---:|---:|"] + [
        f"| {k} | {rep['judge'][k + '_judged']} | {rep['judge'][k + '_yes']} |" for k in ("all", "eval_final", "hand", "train")]
    open(os.path.join(data, "report.md"), "w").write("\n".join(L) + "\n")


def export(src, dst):
    """The LoRA file: per record the exact prompt text (boot prefix, slot, earlier turns) and the completion (a call up to
    </tool_call>, or an answer with its <|im_end|>). Loss on the completion only."""
    n = 0
    with open(dst, "w") as f:
        for x in load(src):
            seg = fmt.render(x["conv"])
            k = max(i for i, (_, tr) in enumerate(seg) if tr)
            comp = seg[k][0] + ("" if seg[k][0].startswith("<tool_call>") else "<|im_end|>")
            f.write(json.dumps({"id": x["id"], "prompt": "".join(t for t, _ in seg[:k]), "completion": comp}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} prompt/completion pairs to {dst}")


def samples(data, out, n=30, seed=5):
    r = random.Random(seed)
    ev = load(os.path.join(data, "eval_dev.jsonl")) + load(os.path.join(data, "eval_test.jsonl"))
    tr = load(os.path.join(data, "train.jsonl"))
    esc = lambda s: (s or "").replace("|", "\\|").replace("\n", " / ")

    def rr(xs, key):
        by = {}
        for x in xs:
            by.setdefault(key(x), []).append(x)
        pick, ks = [], sorted(by)
        while len(pick) < n and any(by.values()):
            for k in ks:
                if len(pick) < n and by[k]:
                    pick.append(by[k].pop(r.randrange(len(by[k]))))
        return pick
    L = ["# Tool-call data v2: samples for review (T95)", "",
         f"{n} EVAL items and {n} TRAIN records drawn at random (seed {seed}), round-robin over the classes. EVAL: the scored",
         "message, its label (`expect`: accepted first calls, '-' = an answer without a tool is also right, empty = no tool is the",
         "only right answer; `args`: '=' exact, '~' contains), earlier turns if any. TRAIN: the conversation in the order the model",
         "sees it; the last assistant output is the target. src: hand (written by hand), llm (the local model's rewrite or answer),",
         "rule (a template with rule noise). judge: the label check of the local model (yes / no / not judged).", "", "## EVAL", ""]
    for i, c in enumerate(rr(ev, lambda c: c["cls"]), 1):
        L += [f"{i}. **{c['cls']}** ({c['split']}, {c['src']}, {c['style']}, {c['lang']}, judge {c.get('judge')})"]
        for t in c["ctx"]:
            L += [f"   - earlier: `{esc(t['user'])}` -> " + ", ".join(f"{s['call']['name']}({esc(json.dumps(s['call']['args'], ensure_ascii=False))})" for s in t["steps"])]
        L += [f"   - message: `{esc(c['text'])}`", f"   - expect: `{c['expect'] or '(no tool)'}` args `{json.dumps(c['args'], ensure_ascii=False)}`"
              + (f" seq `{c['seq']}`" if c["seq"] else "") + (f" answer_has `{c['answer_has']}`" if c["answer_has"] else ""), ""]
    L += ["## TRAIN", ""]
    for i, x in enumerate(rr(tr, lambda x: x["cls"]), 1):
        L += [f"{i}. **{x['cls']}** / {x['kind']} ({x['src']}, {x['lang']})"]
        if x["conv"]["slot"]:
            L += [f"   - memory slot: {esc('; '.join(x['conv']['slot']))}"]
        for t in x["conv"]["turns"]:
            L += [f"   - user: `{esc(t['user'])}`"]
            for s in t["steps"]:
                L += [f"   - call: `{s['call']['name']}({esc(json.dumps(s['call']['args'], ensure_ascii=False))})`" +
                      (f" -> `{esc(s['result'][:120])}`" if s.get("result") else " **(target)**" if s.get("result") is None else "")]
            if t["answer"]:
                L += [f"   - answer: {esc(t['answer'][:300])}"]
        L += [""]
    open(out, "w").write("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "assemble":
        assemble(a[1], a[2], a[3])
    elif a[0] == "final":
        final(a[1], a[2], a[3], a[4])
    elif a[0] == "judge_no":
        judge_no(a[1], a[2])
    elif a[0] == "export":
        export(a[1], a[2])
    elif a[0] == "samples":
        samples(a[1], a[2])
    else:
        sys.exit(__doc__)
