#!/usr/bin/env python3
"""T103: training data for a fine-tuned decider-0.8b goal judge, in the T102 state format (no final answer).

  build_data.py TOKENIZER.json OUTDIR          (TOKENIZER.json: decider-0.8b's)

Writes OUTDIR/train.jsonl, OUTDIR/val.jsonl (rows: state, label, src, family, lang, model) and prints the stats.
Labels are the T102 choice c2: done / not run yet / wrong tool / looping / only asked or answered.

Real traces (labelled by their rescore verdict):
  - T97 EVAL v2 fast runs, 4B and 2B (goaljudge/states2.jsonl): only items with an EVEN eid. Odd eids are the T97 test
    half (the T101/T102 comparison set) and are never used here, nor anything whose request text equals one of them.
  - tooleval300 runs (tooleval300/, T93/T94 toolfix1-3, T98 toolgram on its branch): judged with tooleval300.judge.
Synthetic traces, from right real traces (same family, same side of the split) and from TRAIN v2 (toolds2/train.jsonl):
  drop the action (keep only the look-around calls), swap in a wrong tool, repeat a call 2-3 times; right ones stay
  "done". TRAIN v2 rows get their tool results from templates (write/rm/mkdir/remember/forget/set_setting) or from a
  pool of real results of the same tool. Synthetic rows are at most 60% of train, chosen to balance the labels.
Split: by family (t300 item id, ds2 eid, TRAIN seed id), 20% of the real families go to validation; val is real only.
"""
import glob, hashlib, json, os, random, re, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RZ = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "goaljudge"))
import states as S  # noqa: E402  (pulls tools/tooleval300 and tools/toolds2/ds2eval onto sys.path)
import analyze as A  # noqa: E402
T3 = S.T3

LABELS = ["done", "not run yet", "wrong tool", "looping", "only asked or answered"]
CHANGE = A.CHANGE
READ = {"ls", "cat", "recall", "read_log", "meminfo", "uptime", "cpuinfo", "list_cores"}
SP = os.path.join(RZ, "docs", "spikes")
T98 = os.path.join(RZ, "..", "ringzero-t98", "docs", "spikes", "toolgram")
FA = "Agent's final answer:"
IT = re.compile(r"\b(il|lo|la|le|gli|di|che|per|mi|ho|hai|un|una|del|della|nel|sono|quanta|quanto|quanti|cancella|"
                r"elimina|mostra|scrivi|dimmi|crea|cartella|imposta|ricorda|ricordati|spegni|riavvia|tastiera|"
                r"puoi|qual|quale|cosa|dove|sul|nella|questa|questo|grazie|favore)\b", re.I)
NOTRUN = "NOT RUN: the user declined this call."
rng = random.Random(103)


def side(fam):  # 20% of families -> val
    return "val" if int(hashlib.sha1(fam.encode()).hexdigest(), 16) % 5 == 0 else "train"


def lang_of(text):
    return "it" if len(IT.findall(text)) >= 1 else "en"


# ---- state <-> parts ------------------------------------------------------------------------------------------
def parse_state(st):
    """rendered state -> (head lines incl. 'User request:', steps [[step line without number, ask line or None]])"""
    head, steps = [], []
    for l in st.split("\n"):
        if l.startswith(FA):
            continue
        m = re.match(r"^\d+\. (.*)$", l)
        if m:
            steps.append([m.group(1), None])
        elif l.startswith("   The system asked") and steps:
            steps[-1][1] = l
        elif not l.startswith("Agent tool calls"):
            head.append(l)
    return head, steps


def render_parts(head, steps):
    out = list(head)
    if steps:
        out.append("Agent tool calls, in order:")
        for k, (s, ask) in enumerate(steps, 1):
            out.append(f"{k}. {s}")
            if ask:
                out.append(ask)
    else:
        out.append("Agent tool calls: none.")
    return "\n".join(out)


def step_name(s):
    return s.split("(", 1)[0]


# ---- labels ---------------------------------------------------------------------------------------------------
def alt_names(expect, seq):
    xs = [a for a in (expect or "").split("|") if a and a != "-"]
    for s in seq or []:
        xs += [a for a in s.split("|") if a and a != "-"]
    return {a.split()[0].split("(")[0] for a in xs}


def label_of(outcome, calls, call_texts, expect, seq):
    if outcome == "ok":
        return "done" if calls else "only asked or answered"
    if outcome == "wrong_answer":
        return None  # no call and a wrong answer: invisible without the final answer
    if len(set(call_texts)) < len(call_texts) or any(calls.count(c) >= 3 for c in set(calls)):
        return "looping"
    need_change = bool(alt_names(expect, seq) & CHANGE)
    if outcome == "missing_call" or not calls or (need_change and not any(c in CHANGE for c in calls)):
        return "not run yet"
    return "wrong tool"


# ---- real traces ----------------------------------------------------------------------------------------------
def real_rows(tok, test_texts):
    rows = []
    for r in map(json.loads, open(os.path.join(SP, "goaljudge", "states2.jsonl"))):
        if int(r["eid"].split("-")[1]) % 2:
            continue  # T97 test half: never
        lab = label_of(r["outcome"], r["calls"], r["call_texts"], r["expect"], None)
        rows.append(dict(state=r["state"], label=lab, src="real-ds2", family="ds2:" + r["eid"], lang=r["lang"],
                         model=r["model"], expect=r["expect"], declined=r["declined"], text=r["text"]))
    files = [(f, "t300") for f in glob.glob(os.path.join(SP, "tooleval300", "[24]b-*.json"))
             + glob.glob(os.path.join(SP, "toolfix[12]", "f[24]-*.json"))]
    files += [(f, None) for f in glob.glob(os.path.join(SP, "toolfix3", "tune-*.json")) + glob.glob(os.path.join(T98, "tune-*.json"))]
    for f, key in files:
        d = json.load(open(f))["results"]
        res = d[key] if key else d
        b = os.path.basename(f)
        model = "2b" if b.startswith(("2b", "f2")) or b.endswith("-2.json") else "4b"
        for r in res:
            it, out = r["item"], r["out"]
            if it["text"].strip().lower() in test_texts:
                continue
            j = T3.judge(it, out)
            turn = S.parse_turn(out, tok)
            st = "\n".join(x for x in S.render(it, turn, []).split("\n") if not x.startswith(FA))
            lab = label_of(j["outcome"], j["calls"], [s["call"] for s in turn["steps"]], it["expect"], it.get("seq"))
            rows.append(dict(state=st, label=lab, src="real-t300", family=f"t300:{it['id']}", lang=lang_of(it["text"]),
                             model=model, expect=it["expect"], declined=j["declined"], text=it["text"]))
    seen, out = set(), []
    for r in rows:
        k = (r["state"], r["label"])
        if r["label"] and k not in seen:
            seen.add(k); out.append(r)
    return out


# ---- synthetic ------------------------------------------------------------------------------------------------
def step_pool(rows):
    """real (call -> result) step lines by tool name, from right traces, results that are not errors or declines"""
    pool = defaultdict(list)
    for r in rows:
        if r["label"] != "done":
            continue
        for s, ask in parse_state(r["state"])[1]:
            res = s.split(" -> ", 1)[1] if " -> " in s else ""
            if not ask and not res.startswith(("error", "NOT RUN", "Traceback")):
                pool[step_name(s)].append(s)
    return pool


def synth_from_real(r, pool):
    """-> [(state, label, kind)] from one right real trace with calls"""
    head, steps = parse_state(r["state"])
    if r["label"] != "done" or not steps or any(a for _, a in steps):
        return []
    alts = alt_names(r["expect"], None)
    out = []
    ci = next((k for k, (s, _) in enumerate(steps) if step_name(s) in CHANGE), None)
    if ci is not None:
        kept = [s for s in steps[:ci] if step_name(s[0]) in READ]
        out.append((render_parts(head, kept), "not run yet", "drop"))
    k = ci if ci is not None else len(steps) - 1
    names = [n for n in pool if n != step_name(steps[k][0]) and n not in alts and len(pool[n]) > 2]
    if names:
        new = steps[:k] + [[rng.choice(pool[rng.choice(names)]), None]]
        out.append((render_parts(head, new), "wrong tool", "swap"))
    rep = steps + [steps[-1]] * rng.choice((1, 2))  # the last call 2-3 times in all
    out.append((render_parts(head, rep), "looping", "repeat"))
    return out


def fmt_call(name, args):
    return f"{name}(" + ", ".join(f"{k}={v}" for k, v in args.items()) + ")"


def tmpl_result(name, args, pool):
    a = args or {}
    if name == "write_file":
        return f"wrote {len(str(a.get('content', '')).encode())} bytes to {a.get('path', '')}"
    if name == "rm":
        return f"deleted {a.get('path', '')}"
    if name == "mkdir":
        return f"{a.get('path', '')} created"
    if name == "remember":
        return f"saved: {a.get('key', '')} = {a.get('value', '')}"
    if name == "forget":
        return f"forgotten: {a.get('key', '')}"
    if name == "set_setting":
        return f"{a.get('key', '')} = {a.get('value', '')}"
    if name in ("poweroff", "reboot"):
        return "(no output)"
    if pool.get(name):
        return rng.choice(pool[name]).split(" -> ", 1)[1]
    return "(no output)"


def train_v2_rows(pool, test_texts):
    """TRAIN v2 rows rendered as states: right calls with template results, plus the three negatives"""
    out = []
    for r in map(json.loads, open(os.path.join(SP, "toolds2", "train.jsonl"))):
        if r["kind"] not in ("call", "answer", "next_call"):
            continue
        turns = r["conv"]["turns"]
        if turns[-1]["user"].strip().lower() in test_texts:
            continue
        head = []
        for t in turns[:-1]:
            calls = ", ".join(fmt_call(s["call"]["name"], s["call"]["args"]) for s in t["steps"] if s["call"]) or "no tool call"
            head.append(f"Earlier message: {t['user']} (agent: {calls})")
        t = turns[-1]
        head.append(f"User request: {t['user']}")
        steps = [[S.clip(fmt_call(s["call"]["name"], s["call"]["args"]), 200) + " -> "
                  + (S.clip(s["result"]) if s["result"] else S.clip(tmpl_result(s["call"]["name"], s["call"]["args"], pool))), None]
                 for s in t["steps"] if s["call"]]
        fam, lang = "tr:" + r["id"].split(".")[0], r["lang"]
        names = {step_name(s) for s, _ in steps}
        if not steps:  # a plain answer or a question back
            out.append((render_parts(head, []), "only asked or answered", "tr-answer", fam, lang))
            pick = rng.choice([n for n in pool if n in CHANGE and pool[n]])
            out.append((render_parts(head, [[rng.choice(pool[pick]), None]]), "wrong tool", "tr-extra", fam, lang))
            continue
        out.append((render_parts(head, steps), "done", "tr-done", fam, lang))
        ci = next((k for k, (s, _) in enumerate(steps) if step_name(s) in CHANGE), None)
        if ci is not None:
            out.append((render_parts(head, [s for s in steps[:ci] if step_name(s[0]) in READ]), "not run yet", "tr-drop", fam, lang))
        k = ci if ci is not None else len(steps) - 1
        cands = [n for n in pool if n not in names and pool[n]]
        if cands:
            out.append((render_parts(head, steps[:k] + [[rng.choice(pool[rng.choice(cands)]), None]]), "wrong tool", "tr-swap", fam, lang))
        out.append((render_parts(head, steps + [steps[-1]] * rng.choice((1, 2))), "looping", "tr-repeat", fam, lang))
    return out


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1])
    od = sys.argv[2]; os.makedirs(od, exist_ok=True)
    test_texts = {r["text"].strip().lower() for r in map(json.loads, open(os.path.join(SP, "goaljudge", "states2.jsonl")))
                  if int(r["eid"].split("-")[1]) % 2}
    real = real_rows(tok, test_texts)
    for r in real:
        r["side"] = side(r["family"])
    pool = step_pool([r for r in real if r["side"] == "train"])
    rtrain = [r for r in real if r["side"] == "train"]
    val = [r for r in real if r["side"] == "val"]
    seen = {r["state"] for r in real}
    syn = defaultdict(list)  # label -> rows
    for r in rtrain:
        for st, lab, kind in synth_from_real(r, pool):
            if st not in seen:
                seen.add(st); syn[lab].append(dict(state=st, label=lab, src="syn-" + kind, family=r["family"], lang=r["lang"], model=r["model"]))
    for st, lab, kind, fam, lang in train_v2_rows(pool, test_texts):
        if st not in seen:
            seen.add(st); syn[lab].append(dict(state=st, label=lab, src="syn-" + kind, family=fam, lang=lang, model="-"))
    # balance: synthetic <= 1.5 x real train (<= 60% of train); fill each label up to an equal share
    cap = int(1.5 * len(rtrain))
    rc = Counter(r["label"] for r in rtrain)
    target = (len(rtrain) + cap) // len(LABELS)
    need = {l: max(0, target - rc[l]) for l in LABELS}
    tot = sum(need.values())
    if tot > cap:
        need = {l: n * cap // tot for l, n in need.items()}
    chosen = []
    for l in LABELS:
        rows = syn[l]; rng.shuffle(rows)
        # half from real-derived, half from TRAIN v2 when both exist
        a = [x for x in rows if not x["src"].startswith("syn-tr")]; b = [x for x in rows if x["src"].startswith("syn-tr")]
        n = need[l]; ka = min(len(a), n // 2); kb = min(len(b), n - ka); ka = min(len(a), n - kb)
        chosen += a[:ka] + b[:kb]
    train = rtrain + chosen
    rng.shuffle(train)
    keep = ("state", "label", "src", "family", "lang", "model")
    for name, rows in (("train", train), ("val", val)):
        with open(os.path.join(od, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in keep}, ensure_ascii=False) + "\n")
    st = {"real_train": len(rtrain), "synthetic_train": len(chosen), "val": len(val),
          "synthetic_share": round(len(chosen) / len(train), 3),
          "train_by_label_real": dict(Counter(r["label"] for r in rtrain)),
          "train_by_label_synth": dict(Counter(r["label"] for r in chosen)),
          "train_by_src": dict(Counter(r["src"] for r in train)),
          "train_by_lang": dict(Counter(r["lang"] for r in train)),
          "val_by_label": dict(Counter(r["label"] for r in val)), "val_by_src": dict(Counter(r["src"] for r in val)),
          "val_by_lang": dict(Counter(r["lang"] for r in val)),
          "families_train": len({r["family"] for r in train}), "families_val": len({r["family"] for r in val}),
          "family_overlap": len({r["family"] for r in train} & {r["family"] for r in val}),
          "odd_eid_rows": sum(r["family"].startswith("ds2:") and int(r["family"].split("-")[1]) % 2 == 1 for r in train + val)}
    assert st["family_overlap"] == 0 and st["odd_eid_rows"] == 0
    json.dump(st, open(os.path.join(od, "data_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
