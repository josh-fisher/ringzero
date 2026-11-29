#!/usr/bin/env python3
"""ptok.py AGENT_RS TOKENIZER_JSON: token count of the boot prefix as agent.rs build_prefix renders it."""
import re, sys
from tokenizers import Tokenizer

src = open(sys.argv[1]).read()
m = re.search(r'const SYSTEM: &str = "(.*?)";\n', src, re.S)
system = re.sub(r'\\\n\s*', '', m.group(1)).replace('\\"', '"')
tools = re.findall(r'r#"(\{"type": "function".*?)"#', src)
head = re.search(r'const TEMPLATE_TOOLS_HEAD: &str = "(.*?)";', src).group(1)
tail = re.search(r'const TEMPLATE_TOOLS_TAIL: &str = "(.*?)";', src).group(1)
un = lambda s: s.encode().decode('unicode_escape').encode('latin1').decode()
text = un(head) + "".join("\n" + t for t in tools) + un(tail) + "\n\n" + system + "<|im_end|>\n"
tk = Tokenizer.from_file(sys.argv[2])
print(len(tools), "tools,", len(tk.encode(text, add_special_tokens=False).ids), "tokens; system",
      len(tk.encode(system, add_special_tokens=False).ids))
