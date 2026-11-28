#!/usr/bin/env python3
"""T75: quality gates and report for the embedder fine-tune data (gen_data.py build calls cap_templates).

  quality.py report DATA_DIR [--baseline OLD_DIR] [--out quality.json]   sizes, languages, diversity, templates
  quality.py samples DATA_DIR OUT.md [--n 50] [--seed N]                  stratified samples for a manual review

Measures, on the queries (q) and on the positives (pos):
  distinct-n    unique word n-grams / all word n-grams (n = 1, 2, 3), on random samples of the same size for both
                data sets (S = 2,000 records, mean of 5 draws), so the numbers compare across sizes
  templates     the share of the most common skeleton (the query with capitalized words, numbers and identifiers
                masked: "when is X's birthday?") and of the most common 2- and 3-word prefix
Gate (gen_data.py build enforces it): no skeleton and no 3-word prefix above 3% of the records.
"""
import json, os, random, re, sys
from collections import Counter

ID = re.compile(r"\b[\w-]*\d[\w.:/-]*|\b\w+[-_.]\w[\w.-]*|\b[A-Z][\w']*")


def words(s):
    return re.findall(r"\w+", s.lower())


def skeleton(q):
    """Template of a query: names (capitalized words), numbers and identifiers masked, lowercased."""
    q = re.sub(r"^\w", lambda m: m.group(0).lower(), q.strip())  # the first word is not a name
    return " ".join(words(ID.sub("X", q)))


def prefix(q, n):
    return " ".join(words(q)[:n])


def cap_templates(recs, share, counts=None):
    """Drop records until no skeleton and no 3-word prefix holds more than share of what is left."""
    rng = random.Random(7)
    recs = list(recs)
    for _ in range(20):
        lim = max(1, int(share * len(recs)))
        keys = (lambda x: skeleton(x["q"]), lambda x: prefix(x["q"], 3))
        over = set()
        for key in keys:
            seen = Counter()
            order = list(range(len(recs)))
            rng.shuffle(order)
            for i in order:
                k = key(recs[i])
                seen[k] += 1
                if seen[k] > lim:
                    over.add(i)
        if not over:
            break
        if counts is not None:
            counts["template_cap"] = counts.get("template_cap", 0) + len(over)
        recs = [x for i, x in enumerate(recs) if i not in over]
    return recs


def distinct(texts, n):
    g = [tuple(w[i:i + n]) for t in texts for w in [words(t)] for i in range(len(w) - n + 1)]
    return len(set(g)) / max(1, len(g))


def load(d):
    return [json.loads(l) for f in ("train.jsonl", "dev.jsonl") for l in open(os.path.join(d, f)) if l.strip()]


def metrics(recs, S=2000, draws=5):
    rng = random.Random(7)
    out = {"records": len(recs), "en": sum(x["lang"] == "en" for x in recs), "it": sum(x["lang"] == "it" for x in recs),
           "unique_queries": len({x["q"].lower() for x in recs}), "unique_positives": len({x["pos"] for x in recs}),
           "mean_query_words": round(sum(len(words(x["q"])) for x in recs) / len(recs), 2)}
    lens = Counter(min(len(words(x["q"])), 20) // 5 for x in recs)
    out["query_words_hist"] = {f"{5 * k}-{5 * k + 4}" if k < 4 else "20+": lens[k] for k in sorted(lens)}
    for side in ("q", "pos"):
        for n in (1, 2, 3):
            v = []
            for _ in range(draws):
                s = rng.sample(recs, min(S, len(recs)))
                v.append(distinct([x[side] for x in s], n))
            out[f"distinct{n}_{side}"] = round(sum(v) / len(v), 4)
    for name, key in (("skeleton", lambda x: skeleton(x["q"])), ("prefix2", lambda x: prefix(x["q"], 2)),
                      ("prefix3", lambda x: prefix(x["q"], 3))):
        c = Counter(key(x) for x in recs)
        out[f"top_{name}"] = [[k, v, round(100 * v / len(recs), 2)] for k, v in c.most_common(5)]
        out[f"distinct_{name}s"] = len(c)
    return out


def report(d, base=None, out=None):
    R = {"new": metrics(load(d))}
    if base:
        R["baseline"] = metrics(load(base))
    keys = [k for k in R["new"] if not k.startswith("top_") and k != "query_words_hist"]
    print("| metric | " + " | ".join(R) + " |\n|---|" + "---|" * len(R))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(R[s][k]) for s in R) + " |")
    for s in R:
        for k in ("top_skeleton", "top_prefix3", "top_prefix2"):
            print(f"{s} {k}: " + "; ".join(f"'{a}' {p}%" for a, _, p in R[s][k]))
    json.dump(R, open(out or os.path.join(d, "quality.json"), "w"), indent=1, ensure_ascii=False)
    return R


def samples(d, out, n=50, seed=11):
    rng = random.Random(seed)
    recs = load(d)
    by = {}
    for x in recs:
        by.setdefault(x["cls"], []).append(x)
    pick, cls = [], sorted(by)
    while len(pick) < n:
        for c in cls:
            if len(pick) < n and by[c]:
                pick.append(by[c].pop(rng.randrange(len(by[c]))))
    esc = lambda s: s.replace("|", "\\|").replace("\n", " / ")
    L = [f"# Embedder fine-tune data: {n} samples for review (T75)", "",
         f"Drawn at random from `{d}` (seed {seed}), round-robin over the classes. q is the user message, pos the entry",
         "that must rank first, neg the hard negatives. src: llm (the local model's message), rule (a seed or rule noise).", ""]
    for i, x in enumerate(pick, 1):
        L += [f"## {i}. {x['cls']} ({x['lang']}, {x.get('style', '-')}, {x.get('src', '-')})", "",
              f"- q: `{esc(x['q'])}`", f"- pos: {esc(x['pos'])}"] + [f"- neg: {esc(t)}" for t in x["neg"]] + [""]
    open(out, "w").write("\n".join(L))
    print(f"wrote {out}: {len(pick)} samples")


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, dflt=None: a[a.index(k) + 1] if k in a else dflt
    if a[0] == "report":
        report(a[1], opt("--baseline"), opt("--out"))
    elif a[0] == "samples":
        samples(a[1], a[2], int(opt("--n", 50)), int(opt("--seed", 11)))
    else:
        sys.exit(__doc__)
