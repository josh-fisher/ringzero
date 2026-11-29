#!/usr/bin/env python3
"""T95: the prompts of the local generator model (stage 2, run by llm_job.py on a GPU host) and their parsers.

  prompts.py rewrite SEEDS_DIR OUT.jsonl [--train-seeds 2400] [--k 3]   rewrites of eval seeds (all) and train seeds (a sample)
  prompts.py answers CAND_DIR OUT.jsonl                                 final answers (no-tool questions, after a tool result)
  prompts.py judge CAND_DIR OUT.jsonl [--train-sample 1500]             label check of eval items (all) and train records

rewrite: per seed, K messages that ask for the same action in a given register and persona (registers and personas
         of T75, tools/embft/paraphrase.py), the seed's must-keep tokens stated; ask_user seeds must stay vague,
         follow-ups see the earlier turn. Also `noq` prompts: new chat and knowledge questions that need no tool.
answers: the assistant's short final answer in the user's language, from the tool result when there is one.
judge:   the same model reads the message (and the earlier turn) and the label (first call, or no call / ask) and
         answers yes or no; the agreement rate is reported and EVAL items judged no are reviewed (build.py)."""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "embft"))
sys.path.insert(0, HERE)
from paraphrase import EN_STYLES, IT_STYLES, PERSONAS, clean, parse_judge  # noqa: E402,F401
import fmt  # noqa: E402

# registers the generator must not write: they are the hand-written style-shift set's (tools/toolds2/hand.py)
BANNED = ("spoken fillers (um, uh, ehm, cioè, tipo)", "SMS abbreviations (nn, cmq, xké, pls, thx, u)", "emoji")

TOOLS_BRIEF = """meminfo, cpuinfo, list_cores, uptime: machine state (also the files /proc/meminfo, /proc/cpuinfo, /proc/uptime)
read_log(n): last n kernel log lines
poweroff, reboot: power (they ask the user to confirm)
set_setting(key, value): only temperature (0 to 2), cores, keyboard (us or it); other settings the user sets with !set
remember(key, value), forget(key), recall(query): the user's own saved facts and notes
ls(path), cat(path): list a directory, read a file (also /proc, /sys, /etc)
write_file(path, content), mkdir(path), rm(path): change files (rm asks to confirm)
run_code(code): Python calculations in a sandbox without files
run_wasm(path, args): programs of /bin on files (wc, sort, rg, jq, sqlite3, lua, python3 FILE.py, head ...)"""


def label(c):
    """The label in words for the judge."""
    e = c["expect"]
    if e == "":
        return "no tool call: the assistant should answer in words" + (" (ask the user what is meant)" if c["cls"] == "ask_user" else "")
    alts = [a for a in e.split("|") if a and a != "-"]
    s = "first call: one of " + ", ".join(alts)
    if c["args"]:
        s += " with " + ", ".join(f"{k} {'equal to' if v[0] == '=' else 'containing'} {v[1:]}" for k, v in c["args"].items())
    if "-" in e.split("|"):
        s += " (answering without a tool is also acceptable)"
    return s


def ctx_text(c):
    return "".join(f"Earlier, the user wrote: {t['user']}\nThe assistant " + (
        "called " + ", ".join(f"{s['call']['name']}({', '.join(f'{k}={v}' for k, v in s['call']['args'].items())})" for s in t["steps"]) + " and " if t["steps"] else "")
        + f"answered: {(t['answer'] or '')[:200]}\n" for t in c["ctx"])


def rewrite_prompt(c, rng, k):
    lang = c["lang"]
    pool = IT_STYLES if lang == "it" else EN_STYLES
    styles = ["mixing Italian and English words in one message, as bilingual people type"] * k if lang == "mix" else rng.sample(pool, k)
    who = rng.choice(PERSONAS)
    must = f"\n- Keep these exactly as written (same characters): {' ; '.join(c['must'])}." if c["must"] else ""
    extra = ""
    if c["cls"] == "ask_user":
        extra = "\n- The request must stay vague: never name which file, value, folder or target is meant."
    elif c["cls"] in ("no_tool",):
        extra = "\n- It is a chat or general knowledge message: it must not ask the computer to do anything."
    elif c["cls"] == "settings_shell":
        extra = "\n- Keep which setting it is and its value."
    elif c["cls"] == "long_noisy":
        extra = "\n- Keep it long: the user first talks about something else, then asks."
    elif c["cls"] == "correction" and not c["ctx"]:
        extra = "\n- Keep the change of mind inside the message: the user first asks one thing, then takes it back and asks the other."
    elif c["cls"] == "slot_answer":
        extra = "\n- The user asks about a fact of their own life that they told the assistant before."
    ctx = ""
    if c["ctx"]:
        ctx = ctx_text(c) + "The message below is the user's next message in the same conversation: keep it a follow-up (it may say it, that, quello).\n"
    langname = {"it": "Italian", "en": "English", "mix": "Italian and English mixed"}[lang]
    lines = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(styles))
    return (f"You help build test data for the assistant of a small command-line operating system. The user is {who}.\n{ctx}"
            f"Message: {c['text']}\n"
            f"Write {k} different messages in {langname} that ask for exactly the same thing, as different people would type them.\n"
            f"Rules:\n- Same action and same target; do not add a second request; do not answer it.{must}{extra}\n"
            f"- No numbering, no quotes around the message, no {', no '.join(BANNED)}.\n"
            f"- Every message starts with different words.\nThe messages, in these styles:\n{lines}\nOutput only the {k} lines.")


NOQ_TOPICS = ["history", "geography", "cooking", "Linux and Unix concepts in general", "programming concepts", "how computers work",
              "language and translation", "everyday advice", "small talk and thanks", "mental arithmetic", "science", "music and films",
              "operating system theory", "what the assistant is and what it can do", "health and sleep tips", "word definitions"]


def noq_prompt(rng, lang):
    t = rng.choice(NOQ_TOPICS)
    who = rng.choice(PERSONAS)
    return (f"Write 8 different short messages that {who} could type to a chat assistant in {'Italian' if lang == 'it' else 'English'}, "
            f"about {t}. Each one must be answerable from general knowledge or be plain chat: it must not ask the computer to read files, "
            f"run programs, change settings, remember facts or check the machine. Vary the length and the wording, one per line, "
            f"no numbering, no {', no '.join(BANNED)}.")


def answer_prompt(r):
    """r: a train record whose last turn needs a final answer (after_result or no_tool)."""
    t = r["conv"]["turns"][-1]
    res = "\n".join(f"Tool {s['call']['name']} returned:\n{s['result'][:1500]}" for s in t["steps"])
    lang = {"it": "Italian", "en": "English", "mix": "the language of most of the user's words"}[r["lang"]]
    if res:
        return (f"You are the system agent of ringzero, a small operating system, answering at its shell.\nThe user wrote: {t['user']}\n"
                f"{res}\nWrite the final answer to the user in {lang}: one to three short sentences, plain text without markdown, "
                f"only facts from the tool result, numbers exactly as they appear there (you may convert kB to MB or GB and round). "
                f"Do not mention tools or files unless the user asked about them. Output only the answer.")
    return (f"You are the system agent of ringzero, a small operating system with its own kernel, answering at its shell.\n"
            f"The user wrote: {t['user']}\nAnswer in {lang}, briefly (at most three sentences), plain text without markdown headers. "
            f"Output only the answer.")


def judge_prompt(items):
    """Several items in one prompt; one line per item: the number, yes or no, then a few words."""
    body = "\n\n".join(f"Item {i + 1}.\n{ctx_text(c)}Message: {c['text']}\nProposed: {label(c)}" for i, c in enumerate(items))
    return (f"You check labels of a test set for the assistant of a small operating system. Its tools:\n{TOOLS_BRIEF}\n"
            f"Rules of the assistant: answer questions about the machine from its files or tools; when the request does not say which "
            f"file, value or target, call nothing and ask; settings other than temperature, cores and keyboard: call nothing, tell the "
            f"user the !set command; chat and knowledge questions: answer without tools; facts about the user: remember / recall.\n"
            f"For each item say whether the proposed first action is right for the message.\n\n{body}\n\n"
            f"Answer with one line per item: the item number, then yes or no, then at most 8 words why.")


def rejudge_prompt(c):
    """Second pass on the items the first pass said no to: the judge predicts the first action without seeing the label."""
    return (f"You decide the first action of the assistant of a small operating system. Its tools:\n{TOOLS_BRIEF}\n"
            f"Rules of the assistant: answer questions about the machine from its files or tools; when the request does not say which "
            f"file, value or target, call nothing and ask; settings other than temperature, cores and keyboard: call nothing, tell the "
            f"user the !set command; chat and knowledge questions: answer without tools; facts about the user: remember / recall.\n\n"
            f"{ctx_text(c)}Message: {c['text']}\n\nWhat is the assistant's first action? Answer with one line only: `CALL tool_name` "
            f"(the first tool it calls) or `NOCALL` (it answers, asks the user, or names the !set command without calling a tool).")


def rejudge_ok(c, out):
    """The second pass agrees with the label: its predicted tool is accepted, or NOCALL where no call is right."""
    m = re.search(r"\b(CALL\s+([a-z_]+)|NOCALL)\b", out)
    bare = re.match(r"\s*`?([a-z_]+)\b", out)  # the judge sometimes writes the call itself: read_log(10)
    if not m and not (bare and bare.group(1) in fmt.SCHEMA):
        return None
    alts = [a for a in c["expect"].split("|") if a]
    if m and m.group(1) == "NOCALL":
        return not alts or "-" in alts
    tool = m.group(2) if m else bare.group(1)
    names = {a.split(" ")[0] for a in alts if a != "-"}
    names |= {"cpuinfo", "list_cores", "cat"} if names & {"cpuinfo", "list_cores"} else set()  # tooleval EQUIV: an alias = its file
    names |= {"cat"} if names & {"uptime", "meminfo"} else set()
    names |= {"read_log"} if "cat" in names and "/proc/kmsg" in c["expect"] else set()
    return tool in names


def parse_lines(o, n):
    return [clean(l) for l in o.splitlines() if clean(l)][:n]


def main():
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    rng = random.Random(11)
    out = open(a[2], "w")
    n = 0
    if a[0] == "rewrite":
        k = opt("--k", 3)
        ev = [json.loads(l) for l in open(os.path.join(a[1], "eval_seeds.jsonl"))]
        tr = [json.loads(l) for l in open(os.path.join(a[1], "train_seeds.jsonl"))]
        tr = [c for c in tr if c["cls"] not in ("after_result",)]
        if opt("--only", "") != "extra":
            rng.shuffle(tr)
        if opt("--only", "") == "train":  # a second job: the eval rewrites are done
            ev = []
        if opt("--only", "") == "extra":  # extra EVAL seeds of thin classes, extra TRAIN seeds of thin classes (k + 2)
            ev = [json.loads(l) for l in open(os.path.join(a[1], "eval_seeds_extra.jsonl"))]
            tr = [json.loads(l) for l in open(os.path.join(a[1], "train_seeds_extra.jsonl"))]
            for c in ev:
                out.write(json.dumps({"id": "rw:" + c["id"], "prompt": rewrite_prompt(c, rng, k), "max_tok": 60 * k}, ensure_ascii=False) + "\n")
            ev, k = [], k + 2
        for c in ev + tr[:opt("--train-seeds", 2400)]:
            out.write(json.dumps({"id": "rw:" + c["id"], "prompt": rewrite_prompt(c, rng, k), "max_tok": 60 * k}, ensure_ascii=False) + "\n")
            n += 1
        for i in range(opt("--noq", 160) if opt("--only", "") != "extra" else 0):
            lang = "it" if i % 5 < 2 else "en"
            out.write(json.dumps({"id": f"noq:{i}:{lang}", "prompt": noq_prompt(rng, lang), "max_tok": 300, "temp": 0.9}) + "\n")
            n += 1
    elif a[0] == "answers":
        for l in open(os.path.join(a[1], "need_answer.jsonl")):
            r = json.loads(l)
            out.write(json.dumps({"id": "ans:" + r["id"], "prompt": answer_prompt(r), "max_tok": 160, "temp": 0.3}, ensure_ascii=False) + "\n")
            n += 1
    elif a[0] == "rejudge":
        for l in open(os.path.join(a[1], "judge_no.jsonl")):
            c = json.loads(l)
            out.write(json.dumps({"id": "rj:" + c["id"], "prompt": rejudge_prompt(c), "max_tok": 20, "temp": 0.0}, ensure_ascii=False) + "\n")
            n += 1
    elif a[0] == "judge":
        rows = [json.loads(l) for l in open(os.path.join(a[1], "judge_in.jsonl"))]
        for i in range(0, len(rows), 6):
            B = rows[i:i + 6]
            out.write(json.dumps({"id": "jd:" + ",".join(r["id"] for r in B), "prompt": judge_prompt(B), "max_tok": 140, "temp": 0.0},
                                 ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} prompts to {a[2]}")


if __name__ == "__main__":
    main()
