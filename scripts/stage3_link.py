"""Loopback bridge for a restricted SSH key with shell and SSH forwarding disabled."""

import argparse
import os
import socket
import socketserver
import subprocess
import sys
import threading


def relay_sub() -> None:
    with socket.create_connection(("127.0.0.1", 8000)) as sock:

        def upload() -> None:
            while data := os.read(0, 65536):
                sock.sendall(data)
            sock.shutdown(socket.SHUT_WR)

        threading.Thread(target=upload, daemon=True).start()
        while data := sock.recv(65536):
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="copatch-gpu")
    parser.add_argument("--relay-sub", action="store_true", help="Cloud side, one connection")
    args = parser.parse_args()
    if args.relay_sub:
        relay_sub()
        return

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            subprocess.run(
                ["ssh", "-T", "-o", "BatchMode=yes", args.host, "sub"],
                stdin=self.request,
                stdout=self.request,
                check=True,
            )

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server(("127.0.0.1", 18000), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
