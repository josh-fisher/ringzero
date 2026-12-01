#!/usr/bin/env python3
"""T99: TRAIN v2.1, the T95 TRAIN with more model-written user messages (no model here; the prompts run on a GPU host
through llm_job.py).

  v21.py prompts TRAIN.jsonl W [--share 0.6]     pick rule records per class up to SHARE model-written, rewrite prompts
                                                 (5 records per prompt) -> W/sel.jsonl, W/rw_in.jsonl
  v21.py prompts2 TRAIN.jsonl W RW_OUT.jsonl [--redo-rejected]
                                                 round 2: the selected records round 1 did not answer, asks left out,
                                                 a change-the-wording rule -> W/rw_in2.jsonl; --redo-rejected (T117, a
                                                 generator that copies more): also those whose rewrite the filters dropped
                                                 (run judge on round 1 first: W/cand.jsonl holds the kept ones)
  v21.py judge W RW_OUT[,RW_OUT2] TRAIN.jsonl                   T75 filters on the rewrites -> W/cand.jsonl, blind label check of the
                                                 kept rewrites -> W/jd1_in.jsonl
  v21.py judge2 W JD1_OUT.jsonl                  the rewrites the check disagrees with: the same check on their original
                                                 rule text -> W/jd2_in.jsonl
  v21.py build W JD1_OUT JD2_OUT TRAIN.jsonl OUT.jsonl [--share 0.5]
                                                 swap the kept rewrites in, exact and near dedup, validator, then trim
                                                 rule records until SHARE of the records are model-written -> OUT.jsonl,
                                                 W/v21_stats.json

Trim (the generator is thermally limited, so not every rule record gets a rewrite): rule records are dropped from the
class with the highest rule share, most template-like first (the most frequent skeleton, then 3-word prefix, of
embft/quality), never below MIN_CLASS records per class.

Only the scored user message (the last turn's) is rewritten; the targets, earlier turns, slots and results stay. Must-keep
tokens: every call argument value of the last turn and every number that the message contains verbatim. Filters are
build.reject (format, must, lang, flip, truncated, vague, register) and extra_reject (copy, lost_value, ask_answer); typo records get one or two typos back, a quarter of
the others rule noise (build.noise).

Label check, judged against the starting case (docs: TESTING): the blind second-pass judge of T95 predicts the first action
(CALL tool or NOCALL) without seeing the label. A rewrite is dropped when the judge disagrees with the label on the
rewrite but agrees on the original text: the rewrite changed the request. If it disagrees on both, the judge is the
weak side (T95: most no's were judge errors) and the rewrite stays."""
import json, math, os, random, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build as B  # noqa: E402
import prompts as PR  # noqa: E402
import validate as V  # noqa: E402
from gen_data import minhash_dups  # noqa: E402
import quality as QL  # noqa: E402

MIN_CLASS = 200

K = 5  # records per rewrite prompt
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def dump(rows, p):
    with open(p, "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def seed_of(x):
    """A build.reject / prompts seed from a TRAIN record: the scored message, its language, class, earlier turns, must."""
    turns = x["conv"]["turns"]
    t = turns[-1]["user"]
    vals = [str(v) for tt in turns[-1:] for s in tt["steps"] for v in s["call"]["args"].values()]
    paths = set(re.findall(r"(?<![\w/])/[\w.\-àèéìòù]+(?:/[\w.\-àèéìòù]+)*", t))
    code = {w for w in (x.strip("?!.,;:'\"") for x in t.split()) if re.search(r"\d", w) and re.search(r"[^\w.,]", w)
            and any(w in v for v in vals)}  # 3**76, 2^10: an expression the call carries
    must = sorted({v for v in vals if v and v in t} | set(NUM.findall(t)) | paths | code, key=len, reverse=True)
    must = [m for i, m in enumerate(must) if not any(m in o for o in must[:i])]  # a number inside a kept path is kept with it
    return dict(id=x["id"], text=t, lang=x["lang"], cls=x["cls"], ctx=turns[:-1], must=must)


def label(x):
    """expect in tooleval300 syntax for prompts.rejudge_ok: the target's first new call of the last turn, or no call."""
    t = x["conv"]["turns"][-1]
    if x["kind"] in ("call", "next_call"):
        s = t["steps"][-1]["call"]
        return s["name"] + (" " + s["args"]["path"] if s["name"] == "cat" and "path" in s["args"] else "")
    if x["kind"] in ("final_answer", "conf_declined"):
        return None  # the label is the answer after a result: the first action check does not apply
    return ""  # answer: no call (ask, !set, chat, slot answer, declined-turn answer)


def rw_prompt(items, rng, change=False):
    who = rng.choice(PR.PERSONAS)
    body = []
    for i, c in enumerate(items, 1):
        pool = PR.IT_STYLES if c["lang"] == "it" else PR.EN_STYLES
        style = "mixing Italian and English words, as bilingual people type" if c["lang"] == "mix" else rng.choice(pool)
        lang = {"it": "Italian", "en": "English", "mix": "Italian and English mixed"}[c["lang"]]
        extra = {"ask_user": " It must stay vague: never name which file, value, folder or target is meant.",
                 "settings_shell": " Keep which setting it is and its value.",
                 "long_noisy": " Keep it long: the user first talks about something else, then asks.",
                 "slot_answer": " The user asks about a fact of their own life that they told the assistant before.",
                 "correction": "" if c["ctx"] else " Keep the change of mind: the user first asks one thing, then takes it back and asks the other."}.get(c["cls"], "")
        ctx = PR.ctx_text(c).replace("\n", " ").strip() + " The message is the next one in the same conversation: keep it a follow-up." if c["ctx"] else ""
        must = f" Keep exactly: {' ; '.join(c['must'])}." if c["must"] else ""
        body.append(f"{i}. [{lang}, {style}]{' ' + ctx if ctx else ''}{must}{extra}\n   Message: {c['text']}")
    return (f"You help build training data for the assistant of a small command-line operating system. The user is {who}.\n"
            f"For each numbered message below, write ONE new message that asks for exactly the same thing, in the language and "
            f"style given in brackets, as that user would type it.\nRules: same action and same target; do not add a second "
            f"request; do not answer it; keep the listed values exactly as written (same characters); a message about the "
            f"user's own things stays in the first person; no quotes, no {', no '.join(PR.BANNED)}."
            + (" Use your own words: do not copy the original sentence, only the listed values stay the same." if change else "") + "\n\n" + "\n".join(body) +
            f"\n\nOutput exactly {len(items)} lines, each the item number, a dot and the new message.")


def jd_prompt(items):
    """The T95 blind pass on several items: one line per item, `N CALL tool` or `N NOCALL`."""
    head = PR.rejudge_prompt(dict(ctx=[], text="X")).split("\n\nMessage:")[0]
    body = "\n\n".join(f"Item {i}.\n{PR.ctx_text(c)}Message: {c['text']}" for i, c in enumerate(items, 1))
    return (f"{head}\n\n{body}\n\nFor each item, what is the assistant's first action? Answer with one line per item: the item "
            f"number, then `CALL tool_name` (the first tool it calls) or `NOCALL` (it answers, asks the user, or names the !set "
            f"command without calling a tool). Write only the tool name, never its arguments, for example:\n1 CALL cat\n2 NOCALL")


def parse_numbered(out, n):
    got = {}
    for l in out.splitlines():
        m = re.match(r"\s*(?:item\s*)?(\d+)\s*[.):-]?\s*(.+)$", l.strip(), re.I)
        if m and 1 <= int(m.group(1)) <= n and int(m.group(1)) not in got:
            got[int(m.group(1))] = m.group(2).strip()
    return got


def cmd_prompts2(train, w, rw_outs, redo=False):
    """Round 2: the selected records no prompt of round 1 answered, without the asks (their answers are not swapped).
    redo: also the records whose round-1 rewrite was filtered out (only W/cand.jsonl counts as done)."""
    R = {x["id"]: x for x in load(train)}
    done = {rid for f in rw_outs for o in load(f) for x in load(os.path.join(w, "rw_in.jsonl")) if x["id"] == o["id"] for rid in x["ids"]}
    if redo:
        done &= {c["id"] for c in load(os.path.join(w, "cand.jsonl"))}
    rng = random.Random(98)
    seeds = [seed_of(R[c["id"]]) for c in load(os.path.join(w, "sel.jsonl")) if c["id"] not in done
             and not (R[c["id"]]["cls"] == "ask_user" and R[c["id"]]["kind"] == "answer")]
    rows = [{"id": f"rw2:{i}", "prompt": rw_prompt(seeds[i:i + K], rng, change=True), "max_tok": 90 * K, "ids": [c["id"] for c in seeds[i:i + K]]}
            for i in range(0, len(seeds), K)]
    dump(rows, os.path.join(w, "rw_in2.jsonl"))
    print(f"{len(done)} answered in round 1, {len(seeds)} left: {len(rows)} prompts")


def cmd_prompts(train, w, share):
    os.makedirs(w, exist_ok=True)
    R = load(train)
    rng = random.Random(99)
    by = {}
    for x in R:
        by.setdefault(x["cls"], []).append(x)
    sel = []
    for cls, xs in sorted(by.items()):
        rule = [x for x in xs if x["src"] == "rule"]
        need = min(len(rule), max(0, math.ceil(share * len(xs)) - (len(xs) - len(rule))))
        sel += rng.sample(rule, need)
    rng.shuffle(sel)
    seeds = [seed_of(x) for x in sel]
    dump(seeds, os.path.join(w, "sel.jsonl"))
    rows = [{"id": f"rw:{i}", "prompt": rw_prompt(seeds[i:i + K], rng), "max_tok": 90 * K, "ids": [c["id"] for c in seeds[i:i + K]]}
            for i in range(0, len(seeds), K)]
    dump(rows, os.path.join(w, "rw_in.jsonl"))
    print(f"{len(sel)} records selected of {len(R)}, {len(rows)} prompts")


def wset(t):
    return set(re.findall(r"\w+", t.lower()))


def extra_reject(x, c, t):
    """Checks against the starting case (the rule text) on top of build.reject: a copy is not a model-written message;
    a rewrite must keep as many words of every call argument as the original had (else the target is no longer
    supported by the message); an ask's answer names what is missing in the original's words, so asks are not swapped."""
    if x["cls"] == "ask_user" and x["kind"] == "answer":
        return "ask_answer"
    a, b = wset(c["text"]), wset(t)
    if a and len(a & b) / len(a | b) >= 0.85:
        return "copy"
    for s_ in x["conv"]["turns"][-1]["steps"]:
        for v in s_["call"]["args"].values():
            vw = wset(str(v))
            if len(vw & b) < len(vw & a):
                return "lost_value"
    return None


def cmd_judge(w, rw_outs, train):
    R = {x["id"]: x for x in load(train)}
    seeds = {c["id"]: c for c in load(os.path.join(w, "sel.jsonl"))}
    ids = {x["id"]: x["ids"] for f in ("rw_in.jsonl", "rw_in2.jsonl") if os.path.exists(os.path.join(w, f))
           for x in load(os.path.join(w, f))}
    rng = random.Random(5)
    st, cand = Counter(), []
    outs = [o for f in rw_outs.split(",") for o in load(f)]
    for o in outs:
        got = parse_numbered(o["out"], len(ids[o["id"]]))
        for j, rid in enumerate(ids[o["id"]], 1):
            c = dict(seeds[rid], must=seed_of(R[rid])["must"])
            t = PR.clean(got.get(j, ""))
            why = "missing" if not t else B.reject(c, t) or extra_reject(R[rid], c, t)
            st[why or "kept"] += 1
            if why:
                continue
            if c["cls"] == "typo":
                t = B.typos(t, rng, c["must"], rng.choice((1, 2)))
            elif rng.random() < 0.25:
                t = B.noise(t, rng, c["must"])
            cand.append(dict(c, new=t))
    st["prompts_answered"] = len(outs)
    st["selected"] = len(seeds)
    dump(cand, os.path.join(w, "cand.jsonl"))
    rows = [{"id": f"j1:{i}", "prompt": jd_prompt([dict(c, text=c["new"]) for c in cand[i:i + 8]]), "max_tok": 120, "temp": 0.0,
             "ids": [c["id"] for c in cand[i:i + 8]]} for i in range(0, len(cand), 8)]
    dump(rows, os.path.join(w, "jd1_in.jsonl"))
    json.dump(st, open(os.path.join(w, "filter_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


def verdicts(w, inp, out):
    ids = {x["id"]: x["ids"] for x in load(os.path.join(w, inp))}
    v = {}
    for o in load(out):
        got = parse_numbered(o["out"], len(ids[o["id"]]))
        for j, rid in enumerate(ids[o["id"]], 1):
            v[rid] = got.get(j)
    return v


def agree(expect, out):
    return None if expect is None or out is None else PR.rejudge_ok(dict(expect=expect), out)


def cmd_judge2(w, jd1_out, train):
    R = {x["id"]: x for x in load(train)}
    v1 = verdicts(w, "jd1_in.jsonl", jd1_out)
    cand = load(os.path.join(w, "cand.jsonl"))
    no = [c for c in cand if agree(label(R[c["id"]]), v1.get(c["id"])) is False]
    rows = [{"id": f"j2:{i}", "prompt": jd_prompt(no[i:i + 8]), "max_tok": 120, "temp": 0.0, "ids": [c["id"] for c in no[i:i + 8]]}
            for i in range(0, len(no), 8)]
    dump(rows, os.path.join(w, "jd2_in.jsonl"))
    print(f"{len(cand)} rewrites, judge disagrees on {len(no)}: {len(rows)} prompts for their originals")


def trim(recs, share, st):
    """Drop rule records until share of recs are llm: from the class with the most rule records relative to its size,
    the most template-like first."""
    msg = lambda x: x["conv"]["turns"][-1]["user"]
    sk = Counter(QL.skeleton(msg(x)) for x in recs)
    pf = Counter(QL.prefix(msg(x), 3) for x in recs)
    by = {}
    for i, x in enumerate(recs):
        by.setdefault(x["cls"], []).append(i)
    pool = {c: sorted((i for i in ix if recs[i]["src"] == "rule"), key=lambda i: (sk[QL.skeleton(msg(recs[i]))], pf[QL.prefix(msg(recs[i]), 3)], recs[i]["id"]))
            for c, ix in by.items()}
    size = {c: len(ix) for c, ix in by.items()}
    llm = sum(x["src"] == "llm" for x in recs)
    n, drop = len(recs), set()
    while llm < share * n:
        cand = [c for c in pool if pool[c] and size[c] > MIN_CLASS]
        if not cand:
            break
        c = max(cand, key=lambda c: (len(pool[c]) / size[c], c))
        drop.add(pool[c].pop()); size[c] -= 1; n -= 1
    st["trim_rule_dropped"] = len(drop)
    return [x for i, x in enumerate(recs) if i not in drop]


def cmd_build(w, jd1_out, jd2_out, train, out, share=0.5):
    R = load(train)
    byid = {x["id"]: x for x in R}
    v1 = verdicts(w, "jd1_in.jsonl", jd1_out)
    v2 = verdicts(w, "jd2_in.jsonl", jd2_out) if os.path.exists(jd2_out) else {}
    st = Counter()
    swap = {}
    for c in load(os.path.join(w, "cand.jsonl")):
        x = byid[c["id"]]
        a1 = agree(label(x), v1.get(c["id"]))
        if a1 is None and label(x) is not None:
            st["judge_unparsed"] += 1
        if a1 is False:
            a0 = agree(label(x), v2.get(c["id"]))
            if a0 is True:
                st["label_drop_rewrite_changed_request"] += 1  # the judge agreed on the original: the rewrite moved it
                continue
            st["label_keep_judge_disagrees_on_both" if a0 is False else "label_keep_original_unjudged"] += 1
        else:
            st["label_ok" if a1 else "label_not_checked_answer_after_result"] += 1
        swap[c["id"]] = c["new"]
    # a rewrite that leaks into EVAL or tooleval300 (the same 9B wrote both sides) goes back to its rule text
    import contam as CT
    D = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2")
    ev = load(os.path.join(D, "eval_test.jsonl")) + load(os.path.join(D, "eval_dev.jsonl"))
    sides = (CT.EvalSide([c["text"] for c in ev] + [t["user"] for c in ev for t in c["ctx"]], extra_entities=CT.eval_entities()), CT.T300())
    for rid in list(swap):
        y = json.loads(json.dumps(byid[rid]))
        y["conv"]["turns"][-1]["user"] = swap[rid]
        why = next((w for sd in sides for w in [sd.leak_rec(y)] if w), None)
        if why:
            st[f"leak_reverted_{why}"] += 1
            del swap[rid]
    new = []
    for x in R:
        if x["id"] in swap:
            x = json.loads(json.dumps(x))
            x["conv"]["turns"][-1]["user"] = swap[x["id"]]
            x["src"] = "llm"
            x["id"] = x["id"] + ".v21"
        new.append(x)
    # exact dedup (message + earlier turns + target) and near dedup within a kind and target tool, as build.final
    key = lambda x: json.dumps(x["conv"], ensure_ascii=False, sort_keys=True)
    seen, ded = set(), []
    for x in new:
        k = key(x)
        if k in seen:
            st["exact_dup"] += 1
            continue
        seen.add(k)
        ded.append(x)
    groups = {}
    for i, x in enumerate(ded):
        groups.setdefault((x["kind"], B.tgt_name(x)), []).append(i)
    drop = set()
    for g in groups.values():
        texts = [ded[i]["conv"]["turns"][-1]["user"] + " || " + " ".join(t["user"] for t in ded[i]["conv"]["turns"][:-1]) for i in g]
        dups = minhash_dups(texts, thr=0.9)
        # keep the model-written side of a near pair: drop the rule one first
        for j in sorted(dups, key=lambda j: ded[g[j]]["src"] == "llm"):
            drop.add(g[j])
    st["near_dup"] = len(drop)
    ded = [x for i, x in enumerate(ded) if i not in drop]
    bad = [x for x in ded if V.check_record(x)]
    st["validator_fail"] = len(bad)
    ded = [x for x in ded if not V.check_record(x)]
    ded = trim(ded, share, st)
    dump(ded, out)
    src = Counter(x["src"] for x in ded)
    st.update(records=len(ded), llm=src["llm"], rule=src["rule"], llm_share=round(src["llm"] / len(ded), 4), swapped=len(swap))
    per = {}
    for x in ded:
        per.setdefault(x["cls"], Counter())[x["src"]] += 1
    json.dump(dict(stats=st, per_class={k: dict(v) for k, v in sorted(per.items())}), open(os.path.join(w, "v21_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prompts":
        cmd_prompts(a[1], a[2], float(a[a.index("--share") + 1]) if "--share" in a else 0.6)
    elif a[0] == "prompts2":
        cmd_prompts2(a[1], a[2], a[3].split(","), redo="--redo-rejected" in a)
    elif a[0] == "judge":
        cmd_judge(a[1], a[2], a[3])
    elif a[0] == "judge2":
        cmd_judge2(a[1], a[2], a[3])
    elif a[0] == "build":
        cmd_build(*a[1:6], share=float(a[a.index("--share") + 1]) if "--share" in a else 0.5)
