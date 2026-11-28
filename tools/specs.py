"""Shared parsing of the OpenSpec specs (openspec/specs/*/spec.md) for spec_check.py, spec_gen.py and wiki_gen.py."""
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECS = os.path.join(ROOT, "openspec", "specs")

# backticked `!name` / `/name` commands and `!set KEY` settings; placeholders and directory names that look like commands
IGNORE = {"name", "cmd", "bin", "lib", "demo", "sys", "home", "notes", "tmp", "boot", "proc", "dev", "etc", "var"}
CMD = re.compile(r"(?:^|(?<=[\s(|]))([!/])([a-z][a-z0-9]*)(?![\w/.])")
SET = re.compile(r"!set ([a-z]+)\b")


def caps():
    return sorted(d for d in os.listdir(SPECS) if os.path.isfile(os.path.join(SPECS, d, "spec.md")))


def text(cap):
    return open(os.path.join(SPECS, cap, "spec.md"), encoding="utf-8").read()


def scan(text, blocks):
    """Commands and setting keys named in backtick spans (and, with blocks, anywhere in fenced code blocks)."""
    cmds, sets = set(), set()
    lines = re.findall(r"`([^`\n]+)`", text)
    if blocks:
        for b in re.findall(r"```[^\n]*\n(.*?)```", text, re.S):
            lines += b.splitlines()
    for line in lines:
        cmds |= {p + n for p, n in CMD.findall(line) if n not in IGNORE}
        sets |= set(SET.findall(line))
    return cmds, sets


def requirement(text, title):
    m = re.search(r"^### Requirement: %s\n(.*?)(?=^### |\Z)" % re.escape(title), text, re.S | re.M)
    if not m:
        raise SystemExit(f"specs: no requirement '{title}'")
    return m.group(1)


def cells(line):
    """One markdown table row: cells split on unescaped |, with \\| turned back into |."""
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def table(body):
    """The first markdown table in body as a list of {header: cell} rows."""
    rows = [l for l in body.splitlines() if l.startswith("|")]
    head = cells(rows[0])
    return [dict(zip(head, cells(r))) for r in rows[2:]]


def ticks(cell):
    """The backticked items of a cell, in order."""
    return re.findall(r"`([^`]*)`", cell)


if __name__ == "__main__":
    assert cells(r"| `a\|b` | c |") == ["`a|b`", "c"]
    assert table("| A | B |\n|---|---|\n| 1 | `x\\|y` |\n") == [{"A": "1", "B": "`x|y`"}]
    assert scan("`!mem` and `!set seed 7` and `/var`", False) == ({"!mem", "!set"}, {"seed"})
    print("specs: self test ok")
