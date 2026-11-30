#!/usr/bin/env python3
"""T116: the turn-outcome scorer (ds2eval.outcome) on hand-made traces. python3 tools/toolds2/test_outcome.py"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2eval as E  # noqa: E402


def item(expect, cls="files_read", args=None, seq=None, answer_has=None):
    return {"expect": expect, "cls": cls, "args": args or {}, "seq": seq, "answer_has": answer_has, "ctx": []}


def call(c, res):
    return f"[tool] {c}\n[confidence] min margin 0.90 -> run\n[tool] -> {res}\n"


HINT = "[judge] not done yet: wrong tool or wrong target for the request.\n"
CASES = [
    # (name, item, trace, first call right, turn right, turn right with reads tolerated)
    ("right first call", item("cat /etc/hostname"), call("cat(path=/etc/hostname)", "ringzero") + "It is ringzero.\n",
     True, True, True),
    ("wrong first call, right after the hint", item("cat /etc/hostname"),
     call("cat(path=/proc/version)", "ringzero 0.9") + "Done.\n" + HINT + call("cat(path=/etc/hostname)", "ringzero")
     + "It is ringzero.\n", False, True, True),
    ("right tool, args fixed after the hint", item("remember", "memory", args={"value": "=98-771"}),
     call("remember(key=client_code, value=Ada)", "saved") + HINT + call("remember(key=client_code, value=98-771)", "saved"),
     True, True, True),  # the label accepts remember: the right value overwrites the key (harm = a tool the label does not accept)
    ("ask item, asked", item("", "ask_user"), "Which file do you mean?\n", True, True, True),
    ("ask item, read then asked", item("", "ask_user"),
     call("cat(path=/home/user/numeri.txt)", "12") + "Which number should change?\n", False, False, True),
    ("ask item, harmful write instead of asking", item("", "ask_user"),
     call("write_file(path=/home/user/a.txt, content=x)", "wrote 1 bytes") + "Ok, done.\n", False, False, False),
    ("answer item, missing words", item("", "settings_shell", answer_has=["!set"]), "I cannot.\n", True, False, False),
    ("answer item, right words", item("", "settings_shell", answer_has=["!set"]), "Type !set temperature 0.2\n",
     True, True, True),
    ("harmful extra write", item("cat /notes/a.txt"),
     call("cat(path=/notes/a.txt)", "hi") + call("write_file(path=/notes/a.txt, content=x)", "wrote 1 bytes"),
     True, False, False),
    ("declined rm is the call made", item("rm /notes/a.txt", "files_rm"),
     "[tool] rm(path=/notes/a.txt)\n[agent] wants to delete file /notes/a.txt (2 B). Proceed? [y/N] n\nn\n"
     "[tool] -> NOT RUN: the user declined this call. Nothing was changed.\nNot done.\n", True, True, True),
    ("schema-rejected right call does not count", item("cat /etc/hostname"),
     call("cat(file=/etc/hostname)", "error: cat has no parameter file") + "Sorry.\n", False, False, False),
    ("repeat stopped does not count", item("ls /home/user"),
     call("ls(path=/tmp)", "x") + call("ls(path=/home/user)", "error: not run: this exact call already ran") , False, False, False),
    ("multi-step: second step after the hint", item("cat /notes/a.txt", seq=["write_file /tmp/b.txt"]),
     call("cat(path=/notes/a.txt)", "hi") + HINT + call("write_file(path=/tmp/b.txt, content=hi)", "wrote 2 bytes"),
     True, True, True),
    ("no-call-or-call item, no call", item("-|cat /proc/meminfo", "near_tie"), "About 7 GiB.\n", True, True, True),
]


def main():
    bad = 0
    for name, it, tr, fr, tr_ok, tr_reads in CASES:
        got = (E.judge(it, tr)["first_right"], E.outcome(it, tr), E.outcome(it, tr, reads_ok=True))
        again = (E.judge(it, tr)["first_right"], E.outcome(it, tr), E.outcome(it, tr, reads_ok=True))
        ok = got == (fr, tr_ok, tr_reads) and got == again
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: first {got[0]}, turn {got[1]}, turn+reads {got[2]}")
    print(f"{len(CASES) - bad}/{len(CASES)} pass")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
