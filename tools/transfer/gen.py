#!/usr/bin/env python3
"""T120: generate BFCL answers with HF transformers (GPU host), one model per run.

  gen.py MODEL_DIR_OR_REPO BFCL_DATA_DIR OUT.jsonl [--cats a,b] [--bs 16]

Prompt: the model's own chat template with the BFCL functions as tools (OpenAI form, BFCL's type mapping), no
system prompt (as BFCL's FC handlers), thinking off, greedy, up to <|im_end|>. Resumes from OUT. A batch that runs
out of GPU memory is retried one item at a time. --cats w2c reads BFCL_v4_w2c.json (w2c.py prep)."""
import json, os, sys

CATS = ["simple_python", "multiple", "parallel", "irrelevance", "live_relevance", "live_irrelevance", "live_simple"]
# BFCL's GORILLA_TO_OPENAPI type mapping (bfcl_eval/constants/type_mappings.py)
T = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean",
     "bool": "boolean", "array": "array", "list": "array", "dict": "object", "object": "object", "tuple": "array",
     "any": "string", "byte": "integer", "short": "integer", "long": "integer", "double": "number", "char": "string"}


def oapi(s):
    if isinstance(s, dict):
        s = {k: oapi(v) for k, v in s.items()}
        if isinstance(s.get("type"), str):
            s["type"] = T.get(s["type"], "string")
        return s
    if isinstance(s, list):
        return [oapi(x) for x in s]
    return s


def tools(funcs):
    return [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                              "parameters": oapi(f["parameters"])}} for f in funcs]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model, data, out = sys.argv[1:4]
    cats = CATS
    bs = 16
    if "--cats" in sys.argv:
        cats = sys.argv[sys.argv.index("--cats") + 1].split(",")
    if "--bs" in sys.argv:
        bs = int(sys.argv[sys.argv.index("--bs") + 1])
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    items = []
    for c in cats:
        for l in open(os.path.join(data, f"BFCL_v4_{c}.json")):
            r = json.loads(l)
            if r["id"] in done:
                continue
            p = tok.apply_chat_template(r["question"][0], tools=tools(r["function"]), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
            items.append((c, r["id"], p))
    items.sort(key=lambda x: len(x[2]))  # similar lengths per batch
    print(f"{len(items)} to generate", flush=True)

    def run(b, mx):
        enc = tok([x[2] for x in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=mx, do_sample=False, eos_token_id=end, pad_token_id=tok.pad_token_id)
        return g[:, enc["input_ids"].shape[1]:]

    with open(out, "a") as f:
        for i in range(0, len(items), bs):
            b = items[i:i + bs]
            mx = 512 if any("parallel" in x[0] for x in b) else 320
            try:
                outs = [(b, run(b, mx))]
            except torch.OutOfMemoryError:  # the longest prompts: one at a time
                torch.cuda.empty_cache()
                outs = [([x], run([x], mx)) for x in b]
            for bb, rows in outs:
                for x, row in zip(bb, rows):
                    f.write(json.dumps({"id": x[1], "cat": x[0], "gen": tok.decode(row).replace(tok.pad_token or "\0", "").split("<|im_end|>")[0]},
                                       ensure_ascii=False) + "\n")
            f.flush()
            print(i + len(b), flush=True)


if __name__ == "__main__":
    main()
