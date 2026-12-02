#!/usr/bin/env python3
"""T129: `/clear` then `/ctx` and `cat /proc/tools` (if any) over the serial port; prints the replies."""
import re, socket, sys, time
P = re.compile(rb"ringzero(?:\[[^\]\n]*\])?> ")
s = socket.create_connection((sys.argv[1], int(sys.argv[2]))); s.settimeout(0.5)
buf = b""
def until(t=60):
    global buf
    t0 = time.time()
    while time.time() - t0 < t:
        m = P.search(buf)
        if m:
            out, buf = buf[:m.start()], buf[m.end():]
            return out.decode(errors="replace")
        try: buf += s.recv(65536)
        except socket.timeout: pass
    return "<<timeout>>"
s.sendall(b"\r"); until(20)
for c in ["/clear", "/ctx"]:
    s.sendall(c.encode() + b"\r"); print(f"$ {c}\n{until()}", flush=True)
