#!/usr/bin/env python3
"""T95 (GPU host): run a JSONL of prompts through a local model served by ollama, stdlib only.

  llm_job.py IN.jsonl OUT.jsonl [--model qwen3.5:9b] [--par 4] [--budget-min 55] [--max-tok 400] [--temp 0.8]

IN rows: {"id": ..., "prompt": ..., ["temp": t], ["max_tok": n]}. OUT rows: {"id", "out", "tok", "s"} appended; a rerun
skips the ids already in OUT, so a job that hits --budget-min is continued by the next one. Thinking is off
(the answers are short and the prompts say exactly what to write). Sampling: ollama's seed is the row index.
The last line printed is a JSON summary (rows, tokens, tok/s, wall, the model's digest from /api/show)."""
import argparse, json, os, sys, threading, time, urllib.request

URL = os.environ.get("OLLAMA", "http://127.0.0.1:11434")


def post(path, body, timeout=600):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--budget-min", type=float, default=55)
    ap.add_argument("--max-tok", type=int, default=400)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    rows = [json.loads(l) for l in open(a.inp) if l.strip()]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [(i, r) for i, r in enumerate(rows) if r["id"] not in done][:a.limit or None]
    info = post("/api/show", {"model": a.model})
    lock, stats = threading.Lock(), {"rows": 0, "tok": 0, "err": 0}
    f = open(a.out, "a")
    it = iter(todo)

    def work():
        while time.time() - t0 < a.budget_min * 60:
            with lock:
                nxt = next(it, None)
            if nxt is None:
                return
            i, r = nxt
            t = time.time()
            try:
                o = post("/api/chat", {"model": a.model, "stream": False, "think": False, "keep_alive": "10m",
                                       "messages": [{"role": "user", "content": r["prompt"]}],
                                       "options": {"temperature": r.get("temp", a.temp), "top_p": 0.95, "seed": i,
                                                   "num_predict": r.get("max_tok", a.max_tok), "num_ctx": 4096}})
            except Exception as e:  # one failed row is logged and skipped; a rerun retries it
                with lock:
                    stats["err"] += 1
                print(f"error {r['id']}: {e}", flush=True)
                continue
            n = o.get("eval_count", 0)
            with lock:
                f.write(json.dumps({"id": r["id"], "out": o["message"]["content"], "tok": n, "s": round(time.time() - t, 2)},
                                   ensure_ascii=False) + "\n")
                f.flush()
                stats["rows"] += 1
                stats["tok"] += n
                if stats["rows"] % 50 == 0:
                    dt = time.time() - t0
                    print(f"{stats['rows']}/{len(todo)} {stats['tok'] / dt:.0f} tok/s {dt:.0f}s", flush=True)

    th = [threading.Thread(target=work) for _ in range(a.par)]
    [x.start() for x in th]
    [x.join() for x in th]
    dt = time.time() - t0
    left = len(todo) - stats["rows"] - stats["err"]
    print(json.dumps({"model": a.model, "digest": info.get("details", {}) | {"modified": info.get("modified_at")},
                      "rows": stats["rows"], "errors": stats["err"], "left": left, "tokens": stats["tok"],
                      "tok_s": round(stats["tok"] / dt, 1), "wall_s": round(dt)}), flush=True)


if __name__ == "__main__":
    main()
