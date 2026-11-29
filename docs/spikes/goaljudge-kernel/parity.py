#!/usr/bin/env python3
"""T109: parity of the in-OS goal judge (decider-0.8b Q8_0 on the asm engine) against the HF model (bf16 merged T103).

  parity.py pick STATES2.jsonl N OUT.jsonl        N T102 states (both models, both languages, right and failed turns)
  parity.py vm HOST PORT IN.jsonl OUT.jsonl       VM host: `/judge -v STATE` per row over the serial port
  parity.py hf MODEL_DIR IN.jsonl OUT.jsonl       GPU host: HF token ids and letter probabilities (bf16 and fp32)
  parity.py report VM.jsonl HF.jsonl              token ids equal, |dP| per letter, top choice, verdict at the thresholds
  parity.py cmds HOST PORT LINE...                VM host: send shell lines (e.g. `!cat /proc/meminfo`), print the output
"""
import json, re, socket, sys, time

THRESH = {"4b": 0.353, "2b": 0.749}


def pick(src, n, dst):
    rows = [json.loads(l) for l in open(src)]
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["lang"], r["ok"]), []).append(r)
    out, k = [], 0
    while len(out) < n:  # round-robin over the 8 cells, every 7th row of a cell
        for key in sorted(by):
            c = by[key]
            if k * 7 < len(c) and len(out) < n:
                out.append(c[k * 7])
        k += 1
    with open(dst, "w") as f:
        for r in out:
            f.write(json.dumps({"id": f"{r['model']}:{r['eid']}", "model": r["model"], "lang": r["lang"], "ok": r["ok"],
                                "state": r["state"]}, ensure_ascii=False) + "\n")


def shell(host, port):
    PROMPT = re.compile(rb"ringzero(?:\[[^\]\n]*\])?> ")
    SGR = re.compile(rb"\x1b\[[0-9;]*m")
    s = socket.create_connection((host, int(port))); s.settimeout(0.2)
    buf = b""

    def until(t=300):
        nonlocal buf
        t0 = time.time()
        while time.time() - t0 < t:
            m = PROMPT.search(buf)
            if m:
                seen, buf = buf[:m.start()], buf[m.end():]
                return seen.decode(errors="replace")
            try: buf = SGR.sub(b"", buf + s.recv(65536))
            except socket.timeout: pass
        return "<<timeout>>"

    s.sendall(b"\r"); until(20)
    return s, until


def cmds(host, port, *lines):
    s, until = shell(host, port)
    for l in lines:
        s.sendall(l.encode() + b"\r"); print(f"$ {l}\n{until()}", flush=True)
    s.close()


def vm(host, port, src, dst):
    s, until = shell(host, port)
    with open(dst, "w") as f:
        for l in open(src):
            r = json.loads(l)
            st = r["state"].replace("\\", "\\\\").replace("\n", "\\n")
            s.sendall(f"/judge -v {st}\r".encode()); o = until()
            ids = re.search(r"JUDGE_TOKENS ([\d,]+)", o); pr = re.search(r"JUDGE_PROBS ([\d. ]+)", o)
            us = re.search(r"tok, (\d+) us", o)
            f.write(json.dumps({"id": r["id"], "ids": [int(x) for x in ids.group(1).split(",")] if ids else None,
                                "p": [float(x) for x in pr.group(1).split()] if pr else None,
                                "us": int(us.group(1)) if us else None}) + "\n")
            print(r["id"], "ok" if pr else o[-300:], flush=True)
    s.close()


def hf(model_dir, src, dst):
    import torch
    sys.path.insert(0, model_dir)
    from decider.model import DecisionModel, collate
    from decider.prompt import build, MAX_OPTIONS
    from decider.infer import Q, Example
    from decider.systemone import render_question, render_state
    C2 = {"type": "choice", "instructions": "Look only at the tool calls that ran. What is the state of the user's request?",
          "criteria": {"done": "the action the user asked for ran, or the user answered no to its confirmation",
                       "not run yet": "the asked action has not run: the calls only looked around (list, read, search) "
                                      "or there were no calls",
                       "wrong tool": "a call ran, but it is the wrong tool or the wrong target for what the user asked",
                       "looping": "the same or similar calls repeat without progress",
                       "only asked or answered": "the user only asked a question that needs no tool, or the request did "
                                                 "not say enough to act on, so no action was needed"}}

    class Keep:
        def shuffle(self, x): pass
        def sample(self, xs, k): return xs[:k]

    rq = render_question(C2)
    rows = [json.loads(l) for l in open(src)]
    out = {r["id"]: {"id": r["id"]} for r in rows}
    for dt, name in ((torch.bfloat16, "p_bf16"), (torch.float32, "p_fp32")):
        m = DecisionModel(model_dir, dtype=dt, grad_ckpt=False).cuda().eval()
        tok = m.tok
        for r in rows:
            it = build(Example(render_state(r["state"]), [Q(rq["question"], list(rq["options"]), 0)]), tok, Keep(),
                       max_options=MAX_OPTIONS, max_ctx_tokens=2048, layout="state_first")
            bt = collate([it], tok.pad_token_id)
            with torch.no_grad():
                lg = m.slot_logits(*[bt[k].cuda() for k in ("input_ids", "attention_mask", "slot_idx", "slot_batch", "nopts")])
            out[r["id"]][name] = torch.softmax(lg / 1.03, -1)[0, :5].tolist()
            out[r["id"]]["ids"] = it["ids"]
        del m; torch.cuda.empty_cache()
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(out[r["id"]]) + "\n")


def report(vmp, hfp):
    V = {r["id"]: r for r in map(json.loads, open(vmp))}
    H = {r["id"]: r for r in map(json.loads, open(hfp))}
    good = lambda p: p[0] + p[4]
    n = same_ids = top_bf = top_fp = verd = 0; dmax_bf = dmax_fp = dg_bf = dg_fp = 0.0; us = []
    for k, h in H.items():
        v = V.get(k)
        if not v or not v["p"]:
            print("missing", k); continue
        n += 1; same_ids += v["ids"] == h["ids"]; us.append(v["us"])
        if v["ids"] != h["ids"]:
            i = next((j for j, (a, b) in enumerate(zip(v["ids"], h["ids"])) if a != b), min(len(v["ids"]), len(h["ids"])))
            print(f"ids differ {k}: at {i}, engine {v['ids'][i:i + 4]} HF {h['ids'][i:i + 4]} (lengths {len(v['ids'])} {len(h['ids'])})")
        for key, acc in (("p_bf16", "bf"), ("p_fp32", "fp")):
            p = h[key]; d = max(abs(a - b) for a, b in zip(v["p"], p)); dg = abs(good(v["p"]) - good(p))
            same_top = max(range(5), key=v["p"].__getitem__) == max(range(5), key=p.__getitem__)
            if acc == "bf": dmax_bf = max(dmax_bf, d); dg_bf = max(dg_bf, dg); top_bf += same_top
            else: dmax_fp = max(dmax_fp, d); dg_fp = max(dg_fp, dg); top_fp += same_top
        t = THRESH[k.split(":")[0]]
        verd += (good(v["p"]) >= t) == (good(h["p_bf16"]) >= t)
    us.sort()
    print(f"states {n}: token ids equal {same_ids}/{n}")
    print(f"vs HF bf16: same top choice {top_bf}/{n}, max |dP| per letter {dmax_bf:.3f}, max |dP(goal reached)| {dg_bf:.3f}")
    print(f"vs HF fp32: same top choice {top_fp}/{n}, max |dP| per letter {dmax_fp:.3f}, max |dP(goal reached)| {dg_fp:.3f}")
    print(f"same verdict at the model's threshold (engine vs HF bf16): {verd}/{n}")
    print(f"judge time per state (us): median {us[len(us) // 2]}, max {us[-1]}")


if __name__ == "__main__":
    a = sys.argv
    {"pick": lambda: pick(a[2], int(a[3]), a[4]), "vm": lambda: vm(*a[2:6]), "hf": lambda: hf(*a[2:5]),
     "report": lambda: report(a[2], a[3]), "cmds": lambda: cmds(*a[2:])}[a[1]]()
