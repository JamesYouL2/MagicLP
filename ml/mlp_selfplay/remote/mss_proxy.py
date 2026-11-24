"""ssh ProxyCommand that connects with a clamped TCP segment size, then relays stdin and stdout.

The path to the experiment box drops large TCP segments, so plain uploads stall after the first window
(a 200 KB scp hung on 2026-11-24). With the maximum segment size set to 1000 bytes a 13 MB scp took 4.5 s.

    ssh -o "ProxyCommand=python3 mss_proxy.py %h %p" HOST ...
    python3 mss_proxy.py HOST PORT [MSS]
"""
from __future__ import annotations

import os
import selectors
import socket
import sys

MSS = 1000


def main() -> int:
    host, port = sys.argv[1], int(sys.argv[2])
    mss = int(sys.argv[3]) if len(sys.argv) > 3 else MSS
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, mss)  # before connect, so the SYN advertises it
    sock.connect((host, port))
    sel = selectors.DefaultSelector()
    sel.register(0, selectors.EVENT_READ)
    sel.register(sock, selectors.EVENT_READ)
    while True:
        for key, _ in sel.select():
            if key.fileobj == 0:
                data = os.read(0, 65536)
                if not data:
                    sock.shutdown(socket.SHUT_WR)
                    sel.unregister(0)
                    continue
                sock.sendall(data)
            else:
                data = sock.recv(65536)
                if not data:
                    return 0
                os.write(1, data)


if __name__ == "__main__":
    raise SystemExit(main())
