#!/usr/bin/env python3
"""T116: first call vs turn outcome on EVAL v2 runs, with paired differences between runs.

  compare.py NAME=DIR,DIR NAME=DIR,DIR ...     (run folders holding eval.json; scored on the current labels)

Per run: first call right, fully right (the T97 label), turn outcome right, and the lenient variant (reads tolerated
on no-call items), with Wilson 95% intervals. Per pair of runs (items in both): the difference of each metric with a
95% bootstrap interval over items (goaljudge-kernel/analyze.py boot_ci)."""
import os, sys
from itertools import combinations

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goaljudge-kernel"))
import analyze as A  # noqa: E402
from tooleval300 import pct  # noqa: E402

M = [("first call right", lambda r: r["first_right"]), ("fully right", lambda r: r["outcome"] == "ok"),
     ("turn outcome right", lambda r: r["turn_right"]), ("turn outcome, reads ok", lambda r: r["turn_right_reads"])]


def main():
    runs = [(a.split("=", 1)[0], A.load(a.split("=", 1)[1])) for a in sys.argv[1:]]
    for name, rows in runs:
        print(f"{name} ({len(rows)} items): " + "; ".join(f"{m} {pct(sum(f(r) for r in rows.values()), len(rows))}" for m, f in M))
    for (na, a), (nb, b) in combinations(runs, 2):
        ids = sorted(set(a) & set(b))
        print(f"{nb} - {na} ({len(ids)} items):")
        for m, f in M:
            pairs = [(f(a[i]), f(b[i])) for i in ids]
            lo, hi = A.boot_ci(pairs)
            d = sum(y - x for x, y in pairs) / len(ids)
            print(f"  {m}: {100 * d:+.1f} points [95% CI {100 * lo:+.1f}, {100 * hi:+.1f}], "
                  f"gained {sum(y and not x for x, y in pairs)}, lost {sum(x and not y for x, y in pairs)}")


if __name__ == "__main__":
    main()
