#!/usr/bin/env python3
"""T74: regression gate for a fine-tuned embedder (the M7 idea for the LLM, applied to the embedder): the model
must stay general and keep the kernel's floors calibrated, not only win on the memory classes.

  gate.py --ft DIR [--base Qwen/Qwen3-Embedding-0.6B] [--out GATE.json] [--squad-en F --squad-it F]
                                                                            GPU host; exit 0 = pass, 1 = fail

Measured for the base and the fine-tuned model, in the kernel format (train.py encode):
  1. general retrieval: heading -> section over the repo's prose (README, INFO, docs/*.md, without the manual and
     the memory research docs, which are near the eval set): top-1 and MRR@10
  2. agreement: cosine between the base and the fine-tuned vector of the same text (every general text)
  3. calibration on the T69 set (memeval kernel ranking): held-out answerable top-1, right no-answer abstentions
     at the kernel floors, median top-1 cosine (RECALL_MIN = 0.55 was set on the base model's scale)
Pass [E thresholds, to revisit after the first run]: general top-1 drop <= 2 points and MRR drop <= 0.02;
agreement mean >= 0.90; no-answer right >= base; median top-1 cosine within 0.05 of base.
  4. (T75) public general retrieval, English and Italian: question -> paragraph over every paragraph of
     SQuAD v1.1 dev (English, CC BY-SA 4.0, rajpurkar.github.io/SQuAD-explorer) and SQuAD-it test (Italian,
     CC BY-SA 4.0, github.com/crux82/squad-it), N_PUBLIC questions each (seed 7); top-1 and MRR@10. Pass: top-1
     drop <= 2 points and MRR drop <= 0.02 per language. The agreement check covers these texts too.
"""
import argparse, glob, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import memeval as M  # noqa: E402
import rerankeval as rr  # noqa: E402
from train import encode, query_text  # noqa: E402

RZ = os.path.dirname(os.path.dirname(HERE))
SKIP = ("MANUAL.md", "MEMORY_", "spikes/")


def general_set(cap=300):
    pairs, seen = [], set()
    files = [RZ + "/README.md", RZ + "/INFO.md"] + sorted(glob.glob(RZ + "/docs/**/*.md", recursive=True))
    for f in files:
        if any(s in f for s in SKIP):
            continue
        for sec in open(f).read().split("\n## ")[1:]:
            head, body = (sec.split("\n", 1) + [""])[:2]
            head, body = head.strip(), re.sub(r"\s+", " ", body).strip()
            if len(body) < 200 or len(head) < 8 or head.lower() in seen:
                continue
            seen.add(head.lower())
            pairs.append((head, body[:600]))
    return pairs[:cap]


N_PUBLIC = 1000


def squad(path, n=N_PUBLIC, seed=7):
    """(questions, gold paragraph index per question, paragraphs) from a SQuAD-format file (.json or .json.gz)."""
    import gzip, random
    J = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
    paras, qs = [], []
    for art in J["data"]:
        for p in art["paragraphs"]:
            paras.append(p["context"])
            qs += [(q["question"].strip(), len(paras) - 1) for q in p["qas"]]
    qs = random.Random(seed).sample(qs, min(n, len(qs)))
    return [q for q, _ in qs], [g for _, g in qs], paras


def vectors(path, texts, dev, bs=16):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float32).to(dev).eval()
    with torch.no_grad():
        out = torch.cat([encode(model, tok, texts[i:i + bs], dev, 512) for i in range(0, len(texts), bs)])
    del model
    return out.cpu()


def measure(path, dev, gen, C, Q, pub=()):
    import torch
    qs = [query_text(h) for h, _ in gen]
    docs = [b for _, b in gen]
    t69 = [query_text(r["q"]) for r in Q] + [t for _, _, t in C]
    pt = [t for _, (pq, _, pp) in pub for t in [query_text(q) for q in pq] + pp]
    V = vectors(path, qs + docs + t69 + pt, dev)
    P, V = V[len(qs) + len(docs) + len(t69):], V[:len(qs) + len(docs) + len(t69)]
    pub_res, o = {}, 0
    for name, (pq, pg, pp) in pub:
        A, B = P[o:o + len(pq)], P[o + len(pq):o + len(pq) + len(pp)]
        o += len(pq) + len(pp)
        S = A @ B.T
        rk = [(S[i] > S[i, g]).sum().item() for i, g in enumerate(pg)]
        pub_res[f"{name}_top1"] = round(100 * sum(r == 0 for r in rk) / len(rk), 1)
        pub_res[f"{name}_mrr10"] = round(sum(1 / (r + 1) for r in rk if r < 10) / len(rk), 4)
    gq, gd, tq, td = V[:len(qs)], V[len(qs):len(qs) + len(docs)], V[len(qs) + len(docs):len(qs) + len(docs) + len(Q)], \
        V[len(qs) + len(docs) + len(Q):]
    S = gq @ gd.T
    ranks = [(S[i] > S[i, i]).sum().item() for i in range(len(gen))]
    R = {"task": rr.TASK, "keys": [k for k, _, _ in C], "rows": [{"q": r["q"], "cos": (tq[i] @ td.T).tolist()}
                                                                  for i, r in enumerate(Q)]}
    sc = M.scored(R, "kernel")
    ho = [s for s in sc if s[0]["split"] == "held-out" and s[0]["cls"] != "noanswer"]
    na = [s for s in sc if s[0]["cls"] == "noanswer"]
    top = [max(x["cos"]) for x in R["rows"]]
    return {"general_top1": round(100 * sum(r == 0 for r in ranks) / len(ranks), 1),
            "general_mrr10": round(sum(1 / (r + 1) for r in ranks if r < 10) / len(ranks), 4),
            "t69_heldout_top1": sum(s[1][0] for s in ho), "t69_heldout_n": len(ho),
            "t69_noanswer_right": sum(s[1][0] for s in na), "t69_noanswer_n": len(na),
            "t69_median_top_cos": round(statistics.median(top), 4), **pub_res}, torch.cat([gq, gd, P])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--out", default="gate.json")
    ap.add_argument("--squad-en")
    ap.add_argument("--squad-it")
    a = ap.parse_args()
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen, C, Q = general_set(), rr.corpus(), M.queries()
    pub = [(n, squad(f)) for n, f in (("squad_en", a.squad_en), ("squad_it", a.squad_it)) if f]
    b, vb = measure(a.base, dev, gen, C, Q, pub)
    f, vf = measure(a.ft, dev, gen, C, Q, pub)
    agree = (vb * vf).sum(-1)
    res = {"general_pairs": len(gen), "public": {n: {"questions": len(x[0]), "paragraphs": len(x[2])} for n, x in pub},
           "base": b, "ft": f,
           "agreement_mean": round(agree.mean().item(), 4), "agreement_min": round(agree.min().item(), 4)}
    checks = {"general_top1": f["general_top1"] >= b["general_top1"] - 2,
              "general_mrr10": f["general_mrr10"] >= b["general_mrr10"] - 0.02,
              "agreement": res["agreement_mean"] >= 0.90,
              "noanswer": f["t69_noanswer_right"] >= b["t69_noanswer_right"],
              "calibration": abs(f["t69_median_top_cos"] - b["t69_median_top_cos"]) <= 0.05}
    for n, _ in pub:
        checks[f"{n}_top1"] = f[f"{n}_top1"] >= b[f"{n}_top1"] - 2
        checks[f"{n}_mrr10"] = f[f"{n}_mrr10"] >= b[f"{n}_mrr10"] - 0.02
    res["checks"], res["pass"] = checks, all(checks.values())
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
