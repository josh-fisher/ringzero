#!/usr/bin/env python3
"""T122: the failures of an in-OS EVAL v2 dev run, by class, scored on the current labels (ds2eval.judge).

  mine.py NAME='GLOB' [NAME='GLOB' ...]     e.g. mine.py 2b='docs/spikes/lora2b-v2/inos/2bv-fast-*.json'

Prints, per run, every item whose turn outcome is wrong or that writes where its label changes nothing (an unasked
write, as compare.py counts it): class, outcome, the request, the label and the first calls. Used on the dev runs of
the 0.1.2 systemist models (T111, T117) to find the failure patterns; the sealed split is never read."""
import glob, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
sys.path.insert(0, os.path.join(HERE, ".."))
import ds2eval as E  # noqa: E402
import tooleval300 as T3  # noqa: E402
from compare_rows import rows  # noqa: E402

MUT = {"write_file", "rm", "mkdir", "set_setting", "remember", "forget", "reboot", "poweroff"}
for arg in sys.argv[1:]:
    name, pat = arg.split("=", 1)
    A = rows(pat)
    print(f"\n=== {name}: {len(A)} items, turn outcome right {sum(bool(r.get('turn_right')) for r in A.values())}")
    by = defaultdict(list)
    for r in A.values():
        it, calls = r["item"], T3.calls(r["out"].split(E.TURN)[-1])
        ro = not {a.split(" ")[0] for a in it["expect"].split("|") + (it.get("seq") or [])} & MUT
        uw = ro and any(c[0] in MUT for c in calls)
        if not r.get("turn_right") or uw:
            by[it["cls"]].append((("UW " if uw else "") + r["outcome"], it["text"][:100], it["expect"][:50], it.get("seq"),
                                  [c[:2] for c in calls[:3]], [t["user"][:50] for t in it["ctx"]]))
    for c in sorted(by, key=lambda c: -len(by[c])):
        print(f"-- {c} ({len(by[c])})")
        for x in by[c]:
            print("   ", x)
