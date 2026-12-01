"""compare.py's item loader (the current labels, ds2eval.judge per item), for scripts that import it (T122 mine.py)."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
import ds2eval as E  # noqa: E402


def rows(pat):
    d = os.path.join(HERE, "..", "..", "docs", "spikes", "toolds2")
    cur = {i["eid"]: i for i in E.items([os.path.join(d, "eval_test.jsonl"), os.path.join(d, "eval_dev.jsonl")])}
    out = {}
    for p in sorted(glob.glob(pat)):
        for r in json.load(open(p))["results"]["ds2"]:
            eid = r["item"]["eid"]
            if eid in cur:
                r = dict(r, item=cur[eid])
                r.update(E.judge(r["item"], r["out"]))
                out[eid] = r
    return out
