#!/usr/bin/env python3
"""T95: the exact text the model sees in ringzero, read from kernel/src/agent.rs and agentd.rs at import, so the
training and eval format cannot drift from the kernel.

  fmt.py check        print the boot prefix size and the fnv-1a of its bytes, then a rendered sample

Turn layout (agent.rs ask, llm.rs generate):
  boot prefix   <|im_start|>system\\n# Tools ... <tools>\\n{18 tool JSON lines}\\n</tools> ... </IMPORTANT>\\n\\n{SYSTEM}<|im_end|>\\n
  user turn     <|im_start|>user\\n{memory slot, first message of a conversation only}{text}<|im_end|>\\n
                <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n                         (think off, the default)
  a call        <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>
                generation stops at </tool_call>; the kernel feeds <|im_end|>\\n
  its result    <|im_start|>user\\n<tool_response>\\nRES\\n</tool_response>\\n(Answer in the language of my message.)<|im_end|>\\n
                then the assistant prefix again
  an answer     TEXT<|im_end|>\\n
  a declined    after a no to a tool's own y/N the kernel ends the turn: the response without the suffix, then the
  y/N           assistant turn `Not done: you answered no, so TOOL did not run. Nothing was changed.<|im_end|>\\n`
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("RZ_SRC") or os.path.join(HERE, "..", "..", "kernel", "src")


def _rust_str(src, name):
    """The value of `const NAME: &str = "...";` (escapes and `\\` line continuations as rustc reads them)."""
    m = re.search(r'const ' + name + r': &str = "((?:[^"\\]|\\.)*)";', src, re.S)
    s = re.sub(r"\\\n\s*", "", m.group(1))
    return re.sub(r'\\(.)', lambda x: {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(x.group(1), x.group(1)), s)


_A = open(os.path.join(SRC, "agent.rs")).read()
SYSTEM = _rust_str(_A, "SYSTEM")
HEAD = _rust_str(_A, "TEMPLATE_TOOLS_HEAD")
TAIL = _rust_str(_A, "TEMPLATE_TOOLS_TAIL")
DECLINED = _rust_str(_A, "DECLINED")
NO_MORE_TOOLS = _rust_str(_A, "NO_MORE_TOOLS")
TOOLS = re.findall(r'^\s*r#"(\{.*?\})"#,', _A[_A.index("const TOOLS"):_A.index("pub(crate) enum Ty")], re.M)
SCHEMA = {json.loads(t)["function"]["name"]: json.loads(t)["function"] for t in TOOLS}
SLOT_HEAD = _rust_str(open(os.path.join(SRC, "agentd.rs")).read(), "SLOT_HEAD")
assert len(TOOLS) == 18 and SYSTEM.startswith("You are the system agent") and len(SCHEMA) == 18

PREFIX = HEAD + "".join("\n" + t for t in TOOLS) + TAIL + "\n\n" + SYSTEM + "<|im_end|>\n"
GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
SUFFIX = "(Answer in the language of my message.)"
# what each tool's own y/N does on a no (agent.rs exec / fs_tool): the text after DECLINED
KEPT = {"poweroff": "The machine stays on.", "reboot": "The machine stays on.", "forget": "The fact is kept."}


def call(name, args):
    """A call as the model writes it (the grammar's canonical layout: one newline between parts)."""
    return "<tool_call>\n<function=" + name + ">\n" + "".join(
        f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items()) + "</function>\n</tool_call>"


def slot(facts):
    """The memory slot agentd puts before the first message of a conversation (facts newest first)."""
    return SLOT_HEAD + "".join(f"- {f}\n" for f in facts) + "\n" if facts else ""


def declined_answer(tool):
    return f"Not done: you answered no, so {tool} did not run. Nothing was changed."


def render(conv):
    """conv: {"slot": [facts], "turns": [{"user": text, "steps": [{"call": {name, args}, "result": str,
    "declined": bool}], "answer": str|None}]}. Returns the list of segments [(text, trained)] where the trained
    ones are the assistant outputs; the caller decides which of them carry loss. The last turn may end at a
    pending assistant prefix (answer None, no steps): that is a prompt to complete."""
    seg = [(PREFIX, False)]
    for ti, t in enumerate(conv["turns"]):
        sl = slot(conv.get("slot")) if ti == 0 else ""
        seg.append((f"<|im_start|>user\n{sl}{t['user']}<|im_end|>\n" + GEN, False))
        for s in t.get("steps", []):
            c = s["call"]
            seg.append((call(c["name"], c["args"]), True))
            if s.get("result") is None and not s.get("declined"):
                return seg  # the target call: generation stops at </tool_call>
            seg.append(("<|im_end|>\n", False))
            if s.get("declined") and c["name"] in ("rm", "poweroff", "reboot", "forget", "write_file"):
                res = DECLINED + " " + s.get("kept", KEPT.get(c["name"], f"{c['args'].get('path', '')} is kept."))
                seg.append((f"<|im_start|>user\n<tool_response>\n{res}\n</tool_response><|im_end|>\n" + GEN, False))
                seg.append((declined_answer(c["name"]) + "<|im_end|>\n", False))  # the kernel writes it
                break
            seg.append((f"<|im_start|>user\n<tool_response>\n{s['result']}\n</tool_response>\n{SUFFIX}<|im_end|>\n" + GEN, False))
        if t.get("answer") is not None:
            seg.append((t["answer"], True))
            seg.append(("<|im_end|>\n", False))
    return seg


def fnv(b):
    h = 0xcbf29ce484222325
    for x in b:
        h = ((h ^ x) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


if __name__ == "__main__":
    print(f"boot prefix {len(PREFIX)} bytes, fnv1a {fnv(PREFIX.encode()):#x}, {len(SCHEMA)} tools")
    s = render({"slot": ["user_name: Ada"], "turns": [{"user": "leggi /notes/a.txt", "steps": [
        {"call": {"name": "cat", "args": {"path": "/notes/a.txt"}}, "result": "ciao"}], "answer": "Il file dice: ciao."}]})
    print("".join(t for t, _ in s[1:]))
