#!/usr/bin/env python3
"""T75 stage 2 (GPU host): a local model writes the user messages and the record rewrites for gen_data.py build.

  paraphrase.py ITEMS NOTES OUT_DIR [--model Qwen/Qwen3.5-4B] [--n 6] [--batch 96] [--budget-min 50] [--only asks|notes]

asks:  per item, one prompt: N messages that ask for the item's information, each in a given language (English
       about 72%, Italian 28%), register (casual, formal, fragment, command, indirect, non-native, typo, long, ...)
       and user persona; the item's must-keep tokens are stated in the prompt and checked again in build.
judge: per item, the same model reads its messages back and answers yes or no for each (a clear request for
       the item's information, one language, no meta talk, no answer); build drops the no's.
notes: per record text (gen_data.py notes.jsonl), one rewrite in other words (language, length, register), the
       prefix, the fact key and every name, number, date and person kept; checked here (keep groups), dropped if not.
Outputs are appended to OUT_DIR/asks.jsonl and OUT_DIR/notes_out.jsonl; a rerun skips what is done, so a job
that hits the time budget (--budget-min) is continued by the next one. Sampling: temperature 0.9, top-p 0.95,
torch seed 7 (GPU sampling is not bit-reproducible: the committed outputs are the reference).
"""
import argparse, json, os, random, re, sys, time

EN_STYLES = ["casual, typed fast on a phone, all lowercase", "polite and formal", "very short: a fragment of 2 to 5 words",
             "a direct command (tell me, show me, look up, find, check)", "indirect (I was wondering..., do you happen to remember...)",
             "written by a non-native English speaker, simple words",
             "long: one sentence that also says why the user is asking", "in a hurry, slightly stressed", "plain and neutral",
             "chatty and friendly", "like a search box query, keywords only",
             "British English, relaxed"]
IT_STYLES = ["informale, scritto in fretta, tutto minuscolo, senza accenti", "formale e cortese", "brevissimo: 2-5 parole",
             "un ordine diretto (dimmi, trovami, fammi vedere, controlla)", "indiretto (mi sai dire..., ti ricordi...)",
             "lungo: una frase che spiega anche il motivo", "colloquiale, con un po' di gergo"]
PERSONAS = ["a retired school teacher in her seventies", "a university student", "a nurse who works night shifts",
            "a software developer", "a parent of two small children", "the owner of a small bakery", "a truck driver",
            "a teenager", "a researcher who writes precisely", "an older man who is not at ease with computers",
            "a busy lawyer", "a musician", "someone living abroad, far from their family", "a farmer",
            "a graphic designer", "a shop assistant", "a retired engineer", "a sports coach"]
SHORT = ["very short: 1 to 3 words", "very short: 2 to 4 words, no verb", "very short: 1 or 2 words and a question mark"]
IT_SHORT = ["brevissimo: 1-3 parole", "brevissimo: 2-4 parole, senza verbo"]


def ask_prompt(it, rng, n):
    slots = []
    for _ in range(n):
        lang = "it" if rng.random() < 0.28 else "en"
        pool = (IT_SHORT if lang == "it" else SHORT) if it["short"] else (IT_STYLES if lang == "it" else EN_STYLES)
        slots.append((lang, rng.choice(pool)))
    slots.sort(key=lambda s: s[0] == "it")  # English first: the model keeps the languages apart better
    who = rng.choice(PERSONAS)
    must = "".join(f"\n- Every message must contain one of these words exactly: {', '.join(g[:6])}." for g in it["must"])
    lines = "\n".join(f"{i + 1}. {'Italian' if l == 'it' else 'English'}, {s}" for i, (l, s) in enumerate(slots))
    p = (f"You help build test data for a personal assistant that keeps a long-term memory of its user. The user is {who}.\n"
         f"Write {n} different messages in which the user asks the assistant about this: {it['ask']}.\n"
         f"Rules:\n- One message per line. Each message is a single sentence: a question or a request, nothing before it.\n"
         f"- The user asks about their own life with my, I, me (mio, mia, io); never your or you about the user's "
         f"things: the assistant has no job, family or birthday, it only remembers the user's.{must}\n"
         f"- Never include the answer.\n- No filler words (um, uh, ehm), no numbering, no quotes, no emoji.\n"
         f"- Every message starts with different words.\nThe messages, in this order:\n{lines}\nOutput only the {n} lines.")
    return p, slots


def note_prompt(x, rng):
    t = x["text"]
    m = re.match(r"^(\[(?:fact|said|episode #)\] )((?:[\w]+): )?", t)
    head = m.group(1) + (m.group(2) if t.startswith("[fact]") and m.group(2) else "")
    lang = rng.choice(("Italian", "English"))
    size = rng.choice(("shorter", "a bit longer, with no new facts", "about as long"))
    reg = rng.choice(("casual", "neutral", "terse, like a note to self", "complete sentences"))
    if t.startswith("[episode"):
        lang, reg = "English", rng.choice(("neutral", "terse, like a log line", "complete sentences"))
    return (f"Rewrite this memory record of a personal assistant in other words.\nRecord: {t}\n"
            f"Rules: start with \"{head}\" exactly. Keep every name, number, date, place, file name and who it is about. "
            f"Write it in {lang}, {size}, {reg}. One line. Output only the rewritten record."), head


def judge_prompt(it, msgs):
    lines = "\n".join(f"{i + 1}. {m['q']}" for i, m in enumerate(msgs))
    return (f"A user of a personal assistant with a memory was asked to write messages asking about this: {it['ask']}.\n"
            f"For each message below answer yes if it is a clear, sensible message in which the user asks for that "
            f"(any language or style, typos are fine), and no if it asks for something else, is not a request, makes no "
            f"sense, mixes two languages, talks about how it was written, or states the answer.\n{lines}\n"
            f"Answer with one line per message: the number, then yes or no.")


def parse_judge(o, n):
    v = {int(m.group(1)) - 1: m.group(2).lower() == "yes" for m in re.finditer(r"(\d+)\W+(yes|no)\b", o, re.I)}
    return [v.get(i, False) for i in range(n)]


def keep_ok(r, x, head):
    if not r.startswith(head) or "\n" in r or len(r) > 320 or r.strip() == x["text"]:
        return False
    low = r.lower()
    return all(any(w.lower().rstrip("'") in low for w in g) for g in x["keep"])


def clean(line):
    line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line.strip())
    return line.strip().strip('"').strip("“”").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("notes")
    ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--budget-min", type=float, default=50)
    ap.add_argument("--only", choices=("asks", "notes", "judge"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(7)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)

    def gen(prompts, max_new):
        x = tok([chat(p) for p in prompts], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = lm.generate(**x, max_new_tokens=max_new, do_sample=True, temperature=0.9, top_p=0.95)
        return [tok.decode(r, skip_special_tokens=True) for r in g[:, x["input_ids"].shape[1]:]]

    stats = {"model": a.model}
    jobs = []
    if a.only in (None, "asks"):
        its = [json.loads(l) for l in open(a.items)]
        path = os.path.join(a.out, "asks.jsonl")
        done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
        todo = [it for it in its if it["id"] not in done][:a.limit or None]
        jobs.append(("asks", todo, path, 40 * a.n))
    if a.only in (None, "notes"):
        ns = [json.loads(l) for l in open(a.notes)]
        path = os.path.join(a.out, "notes_out.jsonl")
        done = {json.loads(l)["text"] for l in open(path)} if os.path.exists(path) else set()
        todo = [x for x in ns if x["text"] not in done][:a.limit or None]
        jobs.append(("notes", todo, path, 90))
    if a.only in (None, "judge"):
        its = {it["id"]: it for it in map(json.loads, open(a.items))}
        path = os.path.join(a.out, "judge.jsonl")
        done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
        jobs.append(("judge", done, path, 8 * a.n))
    for kind, todo, path, max_new in jobs:
        if kind == "judge":  # the asks of this same run count too
            src = os.path.join(a.out, "asks.jsonl")
            todo = [x for x in map(json.loads, open(src)) if x["id"] not in todo and x["msgs"]][:a.limit or None]
        rng = random.Random(7)
        n_ok = n_all = toks = 0
        t0 = time.time()
        with open(path, "a") as f:
            for i in range(0, len(todo), a.batch):
                if (time.time() - t_start) / 60 > a.budget_min:
                    print(f"{kind}: time budget reached, {i} of {len(todo)} done; rerun to continue", flush=True)
                    break
                B = todo[i:i + a.batch]
                if kind == "asks":
                    P = [ask_prompt(it, rng, a.n) for it in B]
                    outs = gen([p for p, _ in P], max_new)
                    for it, (_, slots), o in zip(B, P, outs):
                        lines = [clean(l) for l in o.splitlines() if clean(l)][:len(slots)]
                        msgs = [{"q": q, "lang": lg, "style": st} for q, (lg, st) in zip(lines, slots)]
                        n_all += len(slots)
                        n_ok += len(msgs)
                        toks += len(tok(o)["input_ids"])
                        f.write(json.dumps({"id": it["id"], "msgs": msgs}, ensure_ascii=False) + "\n")
                elif kind == "judge":
                    outs = gen([judge_prompt(its[x["id"]], x["msgs"]) for x in B], max_new)
                    for x, o in zip(B, outs):
                        v = parse_judge(o, len(x["msgs"]))
                        n_all += len(v)
                        n_ok += sum(v)
                        toks += len(tok(o)["input_ids"])
                        f.write(json.dumps({"id": x["id"], "ok": v}) + "\n")
                else:
                    P = [note_prompt(x, rng) for x in B]
                    outs = gen([p for p, _ in P], max_new)
                    for x, (_, head), o in zip(B, P, outs):
                        r = clean(o.splitlines()[0]) if o.strip() else ""
                        good = keep_ok(r, x, head)
                        n_all += 1
                        n_ok += good
                        toks += len(tok(o)["input_ids"])
                        f.write(json.dumps({"text": x["text"], "rewrite": r if good else None, "raw": r}, ensure_ascii=False) + "\n")
                f.flush()
                dt = time.time() - t0
                print(f"{kind} {i + len(B)}/{len(todo)} ok {n_ok}/{n_all} {toks / dt:.0f} tok/s "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB {dt:.0f}s", flush=True)
        stats[kind] = {"done": n_all, "ok": n_ok, "tokens": toks, "s": round(time.time() - t0)}
    stats["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(json.dumps(stats))
    with open(os.path.join(a.out, "runs.jsonl"), "a") as f:
        f.write(json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
