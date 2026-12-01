#!/usr/bin/env python3
"""T120: score gen.py outputs with BFCL's own AST checker (bfcl_eval 2026.3.23) and count ringzero schema bleed.

  score.py BFCL_PKG_DIR stock2b=OUT.jsonl sys2b=OUT.jsonl ...     (Mac, pure Python)

BFCL_PKG_DIR holds the unpacked bfcl_eval wheel. The checker is imported as is; only its model-config lookup is
stubbed (it only asks whether to turn '.' into '_' in names, which is False for local Qwen handlers). Decoding: the
Qwen3.5 template's <tool_call><function=..><parameter=..> blocks (values coerced by the BFCL parameter type, as an
XML tool parser does), with the Qwen3 JSON form inside <tool_call> as a fallback. Relevance / irrelevance follow
BFCL's relevance_file_runner: irrelevance is right when no call decodes, relevance when at least one does."""
import ast, json, math, os, re, sys, types

RZ_TOOLS = {'cat', 'cpuinfo', 'forget', 'list_cores', 'ls', 'meminfo', 'mkdir', 'poweroff', 'read_log', 'reboot',
            'recall', 'remember', 'rm', 'run_code', 'run_wasm', 'set_setting', 'uptime', 'write_file'}
RZ_NAMED = {'set_setting', 'run_wasm', 'remember', 'recall', 'write_file'}
RZ_PATH = re.compile(r"/var/lib/ringzero|ringzero", re.I)
LINUX_PATH = re.compile(r"/(proc|sys)/[a-z]")
CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)(?:</function>|</tool_call>|$)", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
JCALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def lit(v):
    for f in (json.loads, ast.literal_eval):
        try:
            return f(v)
        except Exception:
            pass
    return v


def coerce(v, t):
    if t == "string":
        return v
    if t == "integer":
        try:
            return int(v)
        except ValueError:
            return lit(v)
    if t == "float":
        try:
            return float(v)
        except ValueError:
            return lit(v)
    if t == "boolean":
        return {"true": True, "false": False}.get(v.strip().lower(), lit(v))
    return lit(v)


def decode(gen, funcs):
    """list of {name: {arg: value}}; [] when no call."""
    ptype = {f["name"]: {k: p.get("type", "string") for k, p in f["parameters"].get("properties", {}).items()}
             for f in funcs}
    out = []
    for name, body in CALL.findall(gen):
        name = name.strip()
        args = {k.strip(): coerce(v, ptype.get(name, {}).get(k.strip(), "any")) for k, v in PARAM.findall(body)}
        out.append({name: args})
    if not out:
        for j in JCALL.findall(gen):
            try:
                c = json.loads(j)
                out.append({c["name"]: dict(c.get("arguments") or {})})
            except Exception:
                pass
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    pkg = sys.argv[1]
    sys.path.insert(0, pkg)
    stub = types.ModuleType("bfcl_eval.constants.model_config")
    stub.MODEL_CONFIG_MAPPING = type("M", (dict,), {"__missing__": lambda s, k: types.SimpleNamespace(underscore_to_dot=False)})()
    sys.modules["bfcl_eval.constants.model_config"] = stub
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from bfcl_eval.constants.enums import Language
    data = os.path.join(pkg, "bfcl_eval", "data")
    arms = dict(a.split("=", 1) for a in sys.argv[2:])
    res = {}  # arm -> id -> (cat, ok)
    bleed = {}
    for arm, path in arms.items():
        res[arm], b = {}, {"calls_rz": 0, "calls_named5": 0, "items_rz_name": 0, "rz_path": 0, "linux_path": 0,
                           "calls_not_offered": 0, "names": {}, "n": 0}
        gens = {json.loads(l)["id"]: json.loads(l)["gen"] for l in open(path)}
        cats = sorted({re.sub(r"_\d.*$", "", i) for i in gens})
        for c in cats:
            ent = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(data, f"BFCL_v4_{c}.json"))}
            pa = os.path.join(data, "possible_answer", f"BFCL_v4_{c}.json")
            gt = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(pa)} if os.path.exists(pa) else {}
            for i, e in ent.items():
                if i not in gens:
                    continue
                g = gens[i]
                calls = decode(g, e["function"])
                if c.endswith("irrelevance"):
                    ok = len(calls) == 0 or all(len(x) == 0 for x in calls)
                elif c.endswith("relevance"):
                    ok = len(calls) > 0
                else:
                    try:
                        ok = bool(calls) and ast_checker(e["function"], calls, gt[i], Language.PYTHON, c, "local")["valid"]
                    except Exception:
                        ok = False
                res[arm][i] = (c, ok)
                offered = {f["name"] for f in e["function"]}
                rz = [n for x in calls for n in x if n in RZ_TOOLS and n not in offered]
                b["n"] += 1
                b["calls_not_offered"] += sum(n not in offered for x in calls for n in x)
                b["calls_rz"] += len(rz)
                b["calls_named5"] += sum(n in RZ_NAMED for n in rz)
                b["items_rz_name"] += bool(rz)
                for n in rz:
                    b["names"][n] = b["names"].get(n, 0) + 1
                b["rz_path"] += bool(RZ_PATH.search(g))
                b["linux_path"] += bool(LINUX_PATH.search(g))
        bleed[arm] = b
    report(res, bleed)


def report(res, bleed):
    arms = list(res)
    cats = sorted({c for a in arms for c, _ in res[a].values()})
    print("| category | n | " + " | ".join(arms) + " |")
    print("|---|---:|" + "---:|" * len(arms))
    for c in cats + ["ALL"]:
        cells, n = [], 0
        for a in arms:
            v = [ok for cc, ok in res[a].values() if c in ("ALL", cc)]
            n, k = len(v), sum(v)
            lo, hi = wilson(k, n)
            cells.append(f"{100 * k / max(n, 1):.1f}% [{lo:.1f}, {hi:.1f}]")
        print(f"| {c} | {n} | " + " | ".join(cells) + " |")
    means = []
    for a in arms:
        per = [sum(ok for cc, ok in res[a].values() if cc == c) / max(1, sum(cc == c for cc, _ in res[a].values())) for c in cats]
        means.append(f"{100 * sum(per) / len(per):.1f}%")
    print("| unweighted mean of categories | | " + " | ".join(means) + " |")
    print()
    print("paired (systemist vs stock), wins / losses, exact sign test p")
    for s, t in (("sys2b", "stock2b"), ("sys4b", "stock4b")):
        if s not in res or t not in res:
            continue
        for c in cats + ["ALL"]:
            ids = [i for i, (cc, _) in res[s].items() if c in ("ALL", cc) and i in res[t]]
            w = sum(res[s][i][1] and not res[t][i][1] for i in ids)
            l = sum(res[t][i][1] and not res[s][i][1] for i in ids)
            print(f"  {s} vs {t} {c}: n {len(ids)}, {w} / {l}, diff {100 * (w - l) / max(len(ids), 1):+.1f} pt, p {sign_p(w, l):.2g}")
    print()
    print(json.dumps(bleed, indent=1))


if __name__ == "__main__":
    main()
