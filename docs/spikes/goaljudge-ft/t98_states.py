#!/usr/bin/env python3
"""T105: judge states (T102 format, no final answer) from T98's in-OS EVAL v2 fast runs, test-half (odd) eids only.

  t98_states.py TOKENIZER.json OUT.jsonl MODEL=RAW.json[,RAW.json] [MODEL=...]

e.g. 4b=4b-fast-0/eval.json,4b-fast-200/eval.json. Verdicts as T97/T103: tools/toolds2/rescore.py on the raw rows
against the cleaned (T96) labels of docs/spikes/toolds2/eval_dev.jsonl joined by eid, so a label difference on the T98
branch cannot change the ground truth. States are built by goaljudge/states.py (row_of), then the final-answer line is
dropped as in goaljudge/judge2.py. Even eids are skipped (only odd eids are calibration data here).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RZ = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "goaljudge"))
import states as S  # noqa: E402
import rescore as R  # noqa: E402  (tools/toolds2 is on sys.path through states)

LABELS = os.path.join(RZ, "docs", "spikes", "toolds2", "eval_dev.jsonl")
FA = "Agent's final answer:"


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1])
    out = []
    for spec in sys.argv[3:]:
        model, files = spec.split("=", 1)
        raw = R.score(R.load(files.split(",")), [LABELS])
        for r in raw:
            if int(r["item"]["eid"].split("-")[1]) % 2 == 0:
                continue
            row = S.row_of(model, r["item"], r["out"], tok)
            assert row["outcome"] == r["outcome"]
            row["state"] = "\n".join(x for x in row["state"].split("\n") if not x.startswith(FA))
            out.append(row)
        s = [r for r in out if r["model"] == model]
        print(model, len(s), "odd-eid turns, ok", sum(r["ok"] for r in s), "failed", sum(not r["ok"] for r in s))
    with open(sys.argv[2], "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
